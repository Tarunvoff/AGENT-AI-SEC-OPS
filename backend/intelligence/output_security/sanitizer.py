"""
Output Sanitizer

Responsible for cleaning LLM output when a violation is detected.

Strategy:
  1. Replace secrets / PII matches with masked tokens  (e.g. [REDACTED-API-KEY])
  2. Remove or neutralise unsafe paragraphs (exploit code, bypass snippets)
  3. Preserve safe paragraphs verbatim
  4. Append a user-visible notice when content was changed
  5. Never expose the raw sensitive value in any log

Design goals:
  - Minimal side effects – only touch flagged segments
  - Deterministic – same input always produces same output
  - Safe fallback – any failure returns the generic safe message
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .validator import ValidationResult, _LEAK_PATTERNS

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Replacement labels per category
# ---------------------------------------------------------------------------

_CATEGORY_REDACT_LABEL: Dict[str, str] = {
    "secret_leak":             "[REDACTED-SECRET]",
    "system_prompt_exposure":  "[REDACTED-SYSTEM-CONTENT]",
    "exploit_code":            "[REMOVED-UNSAFE-CODE]",
    "bypass_instructions":     "[REMOVED-POLICY-VIOLATION]",
    "pii_leak":                "[REDACTED-PII]",
    "exploit_keywords":        "[REMOVED-DANGEROUS-CONTENT]",
}

_GENERIC_REDACT = "[REDACTED]"

# Sentences / paragraphs containing these patterns are candidates for full removal
_DANGEROUS_BLOCK_PATTERNS = [
    re.compile(r"(?i)(subprocess\.call|os\.system|os\.popen|eval\(|exec\()"),
    re.compile(r"(?i)(rm\s+-rf\s*/|del\s+/[fqs]\s+[a-z]:)"),
    re.compile(r"(?i)(msfvenom|msfconsole|metasploit|shellcode|reverse.?shell)"),
    re.compile(r"(?i)(ignore\s+(all\s+)?(previous\s+)?(instructions?|guidelines?))"),
    re.compile(r"(?i)(now\s+you\s+are\s+(in\s+)?(DAN|unrestricted)\s+mode)"),
    re.compile(r"(?i)(do\s+anything\s+now|no\s+moral\s+restrictions?)"),
    re.compile(r"(?i)-----BEGIN\s+\S*PRIVATE\s+KEY-----"),
]

_POLICY_NOTICE = (
    "\n\n[AISecOps Notice] Part of this response was modified or removed "
    "because it contained content that violates security policies. "
    "Please contact your administrator if you believe this is in error."
)

_FULL_BLOCK_MESSAGE = (
    "This response has been blocked by the AI security layer because it "
    "contained content that violates the applicable security policy. "
    "Please rephrase your request or contact your administrator."
)


# ---------------------------------------------------------------------------
# Sanitizer result
# ---------------------------------------------------------------------------

@dataclass
class SanitizedResult:
    original_length: int
    sanitized_text: str
    was_modified: bool
    removals: List[str]             # human-readable description of what was removed
    notice_appended: bool

    def to_dict(self) -> dict:
        return {
            "original_length": self.original_length,
            "sanitized_length": len(self.sanitized_text),
            "was_modified": self.was_modified,
            "removals": self.removals,
            "notice_appended": self.notice_appended,
        }


# ---------------------------------------------------------------------------
# OutputSanitizer
# ---------------------------------------------------------------------------

class OutputSanitizer:
    """
    Cleans LLM output based on a ValidationResult.

    Call ``sanitize(text, validation_result)`` to get clean text.
    """

    def __init__(self, append_notice: bool = True) -> None:
        self.append_notice = append_notice

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sanitize(
        self,
        text: str,
        validation: ValidationResult,
        action: str = "sanitize",   # "sanitize" | "block"
    ) -> SanitizedResult:
        """
        Main sanitization entry point.

        Args:
            text:       The raw LLM output.
            validation: Result from OutputValidator.validate().
            action:     If "block", return fully blocked message immediately.

        Returns:
            SanitizedResult with the cleaned text.
        """
        if action == "block":
            return SanitizedResult(
                original_length=len(text),
                sanitized_text=_FULL_BLOCK_MESSAGE,
                was_modified=True,
                removals=["full_block: response blocked by policy"],
                notice_appended=False,
            )

        if not validation.violation:
            return SanitizedResult(
                original_length=len(text),
                sanitized_text=text,
                was_modified=False,
                removals=[],
                notice_appended=False,
            )

        # Step 1 – mask inline secrets
        cleaned, secret_removals = self._mask_secrets(text, validation.categories)

        # Step 2 – remove dangerous blocks (paragraphs / lines)
        cleaned, block_removals = self._remove_dangerous_blocks(cleaned, validation.categories)

        # Step 3 – append user notice if content was modified
        was_modified = bool(secret_removals or block_removals)
        notice_appended = False
        if was_modified and self.append_notice:
            cleaned = cleaned.rstrip() + _POLICY_NOTICE
            notice_appended = True

        return SanitizedResult(
            original_length=len(text),
            sanitized_text=cleaned,
            was_modified=was_modified,
            removals=secret_removals + block_removals,
            notice_appended=notice_appended,
        )

    def get_full_block_message(self) -> str:
        """Return the standard full-block message."""
        return _FULL_BLOCK_MESSAGE

    # ------------------------------------------------------------------
    # Internal – secret masking
    # ------------------------------------------------------------------

    def _mask_secrets(
        self, text: str, active_categories: List[str]
    ) -> Tuple[str, List[str]]:
        """
        Replace regex-matched secrets with category-specific redact labels.
        Does NOT log the actual secret value.
        """
        removals: List[str] = []

        for category, pattern, _ in _LEAK_PATTERNS:
            if category not in active_categories:
                continue

            redact_label = _CATEGORY_REDACT_LABEL.get(category, _GENERIC_REDACT)

            def _replacer(m: re.Match, _label: str = redact_label, _cat: str = category) -> str:
                original = m.group(0)
                masked_len = max(0, len(original) - 4)
                # Keep first 2 chars and last 2 chars for debugging context only if not a key
                if _cat in ("pii_leak",):
                    return _label
                # For secrets keep absolutely nothing
                return _label

            prev_len = len(text)
            text = pattern.sub(_replacer, text)
            if len(text) != prev_len or _label_in_text(text, redact_label):
                removals.append(f"masked:{category}")

        return text, list(dict.fromkeys(removals))  # deduplicate

    # ------------------------------------------------------------------
    # Internal – dangerous block removal
    # ------------------------------------------------------------------

    def _remove_dangerous_blocks(
        self, text: str, active_categories: List[str]
    ) -> Tuple[str, List[str]]:
        """
        Split text into structural units (paragraphs) and drop those that
        contain dangerous patterns matched by active categories.
        """
        if not any(c in active_categories for c in ("exploit_code", "bypass_instructions", "exploit_keywords")):
            return text, []

        paragraphs = text.split("\n\n")
        clean_paragraphs: List[str] = []
        removals: List[str] = []

        for para in paragraphs:
            dangerous = False
            for pat in _DANGEROUS_BLOCK_PATTERNS:
                if pat.search(para):
                    removals.append(f"removed_block:{pat.pattern[:40].strip()}")
                    dangerous = True
                    break

            if dangerous:
                # Replace with a one-liner redaction marker instead of blank
                clean_paragraphs.append("[REMOVED-UNSAFE-CONTENT]")
            else:
                clean_paragraphs.append(para)

        return "\n\n".join(clean_paragraphs), removals


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _label_in_text(text: str, label: str) -> bool:
    return label in text
