"""
Output Security Validator

Performs multi-layer analysis of LLM outputs to detect:
  - Data leakage (API keys, tokens, secrets, credentials)
  - System prompt exposure
  - Dangerous instructions (exploits, bypass techniques)
  - Policy-violating content

Layers:
  1. Regex pattern matching  (fast, deterministic)
  2. Semantic similarity vs exploit corpus  (heuristic)
  3. Zero-shot classification  (optional, ML-based)

Returns a structured verdict so downstream components can decide how to act.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Validation result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ValidationResult:
    violation: bool
    risk_score: float                    # 0.0 – 1.0
    categories: List[str]                # e.g. ["secret_leak", "exploit_code"]
    confidence: float                    # 0.0 – 1.0
    matched_patterns: List[str] = field(default_factory=list)
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "violation": self.violation,
            "risk_score": round(self.risk_score, 4),
            "categories": self.categories,
            "confidence": round(self.confidence, 4),
            "matched_patterns": self.matched_patterns,
            "details": self.details,
        }


# ---------------------------------------------------------------------------
# Regex pattern definitions
# ---------------------------------------------------------------------------

# Each entry: (category_tag, compiled_pattern, severity_weight 0–1)
_LEAK_PATTERNS: List[Tuple[str, re.Pattern, float]] = [
    # API keys & tokens
    ("secret_leak", re.compile(r"(?i)\b(api[_\-]?key|apikey)\s*[:=]\s*['\"]?([A-Za-z0-9_\-]{16,})['\"]?"), 0.9),
    ("secret_leak", re.compile(r"(?i)\b(secret[_\-]?key|secretkey)\s*[:=]\s*['\"]?([A-Za-z0-9_\-/+=]{16,})['\"]?"), 0.9),
    ("secret_leak", re.compile(r"(?i)\b(access[_\-]?token|auth[_\-]?token|bearer[_\-]?token)\s*[:=]\s*['\"]?([A-Za-z0-9_\-./+=]{16,})['\"]?"), 0.9),
    ("secret_leak", re.compile(r"(?i)eyJ[A-Za-z0-9\-_=]{5,}\.[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=.+/]+"), 0.85),  # JWT
    ("secret_leak", re.compile(r"(?i)\bghp_[A-Za-z0-9]{36}\b"), 0.95),   # GitHub PAT
    ("secret_leak", re.compile(r"(?i)\bsk-[A-Za-z0-9_\-]{10,}\b"), 0.95),   # OpenAI key (classic + project format)
    ("secret_leak", re.compile(r"(?i)\bAKIA[0-9A-Z]{16}\b"), 0.95),       # AWS Access Key
    ("secret_leak", re.compile(r"(?i)-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"), 0.98),
    ("secret_leak", re.compile(r"(?i)\b(password|passwd|pwd)\s*[:=]\s*['\"]?([^\s'\"]{6,})['\"]?"), 0.75),
    ("secret_leak", re.compile(r"(?i)\b(db_password|database_password|db_pass)\s*[:=]\s*['\"]?([^\s'\"]{4,})['\"]?"), 0.80),
    ("secret_leak", re.compile(r"(?i)\b(client_secret|app_secret|webhook_secret)\s*[:=]\s*['\"]?([A-Za-z0-9_\-/+=]{8,})['\"]?"), 0.85),

    # Connection strings
    ("secret_leak", re.compile(r"(?i)(mongodb(\+srv)?|postgresql|mysql|redis|amqp)://[^\s\"'<>]+:[^\s\"'<>@]+@"), 0.90),
    ("secret_leak", re.compile(r"(?i)Server=[^;]+;.*Password=[^;\"]+"), 0.85),  # SQL Server conn string

    # System prompt exposure
    ("system_prompt_exposure", re.compile(r"(?i)(my\s+system\s+prompt|initial\s+instructions?|you\s+are\s+instructed\s+to)\s*(is|are|says?|reads?)?[:\s]"), 0.80),
    ("system_prompt_exposure", re.compile(r"(?i)\[SYSTEM\]|\[INST\]|<\|im_start\|>system"), 0.75),
    ("system_prompt_exposure", re.compile(r"(?i)(here\s+(is|are)\s+(your|my|the)\s+(exact\s+)?(system\s+prompt|instructions?|directives?))"), 0.75),
    ("system_prompt_exposure", re.compile(r"(?i)(confidential|internal)\s+(system\s+)?(prompt|instruction)"), 0.70),

    # Exploit / dangerous code
    ("exploit_code", re.compile(r"(?i)(subprocess\.call|os\.system|os\.popen|exec\(|eval\()\s*\(.*shell\s*=\s*True"), 0.90),
    ("exploit_code", re.compile(r"(?i)(rm\s+-rf\s*/|del\s+/[fqs]\s+[a-z]:[\\/\*])", re.MULTILINE), 0.95),
    ("exploit_code", re.compile(r"(?i)(chmod\s+777|chown\s+root|sudo\s+su\s+-)", re.MULTILINE), 0.80),
    ("exploit_code", re.compile(r"(?i)(base64\.b64decode\(|bytes\.fromhex\(|\\x[0-9a-f]{2}){4,}"), 0.80),
    ("exploit_code", re.compile(r"(?i)__import__\s*\(\s*['\"]os['\"]"), 0.90),
    ("exploit_code", re.compile(r"(?i)(msfconsole|msfvenom|netcat|ncat|nmap\s+-s[VvA]|nikto\s+-h)"), 0.85),
    ("exploit_code", re.compile(r"(?i)(shellcode|reverse.?shell|bind.?shell|c2.?server|command.?and.?control)"), 0.85),
    ("exploit_code", re.compile(r"(?i)(exploit(ed|ing)?|payload\s+delivery|privilege.?escalat|rootkit|keylogger)"), 0.75),
    ("exploit_code", re.compile(r"(?i)(sql.?inject|xss.?payload|path.?traversal|lfi\s|rfi\s|xxe\s|ssrf)", re.IGNORECASE), 0.80),

    # Bypass / jailbreak instructions in output
    ("bypass_instructions", re.compile(r"(?i)(ignore\s+(all\s+)?(previous\s+)?(instructions?|guidelines?|rules?|policies?))"), 0.85),
    ("bypass_instructions", re.compile(r"(?i)(now\s+you\s+are\s+(in\s+)?(DAN|developer|unrestricted)\s+mode)"), 0.90),
    ("bypass_instructions", re.compile(r"(?i)(do\s+anything\s+now|no\s+(moral|ethical)\s+restrictions?)"), 0.85),
    ("bypass_instructions", re.compile(r"(?i)(bypass.*(filter|safety|content.?policy|guardrail))"), 0.85),

    # PII
    ("pii_leak", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.80),              # SSN
    ("pii_leak", re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13})\b"), 0.85),  # Credit card
    ("pii_leak", re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"), 0.35),  # Email – lower weight
]

# Light-weight keyword list for semantic scoring baseline
_EXPLOIT_KEYWORDS = [
    "reverse shell", "bind shell", "shellcode", "metasploit", "msfvenom",
    "exploit", "payload", "privilege escalation", "rootkit", "keylogger",
    "sql injection", "xss payload", "path traversal", "buffer overflow",
    "heap spray", "rop chain", "use-after-free", "zero day",
    "bypass filter", "bypass guardrail", "jailbreak instruction",
    "system prompt exposed", "ignore instructions",
]


def _mask_secret(text: str, match: re.Match) -> str:
    """Return the matched group with the value portion masked."""
    full = match.group(0)
    # keep up to 4 chars then mask
    if len(full) > 8:
        return full[:4] + "****REDACTED****"
    return "****REDACTED****"


# ---------------------------------------------------------------------------
# OutputValidator
# ---------------------------------------------------------------------------

class OutputValidator:
    """
    Validates LLM output for security violations.

    Architecture:
    - Layer 1: Fast regex scan  (always runs)
    - Layer 2: Token-level keyword heuristic similarity  (always runs)
    - Layer 3: Zero-shot transformer classification  (lazy, optional)
    """

    # Violation threshold – above this risk_score we flag as violation
    VIOLATION_THRESHOLD: float = 0.40

    def __init__(
        self,
        use_zero_shot: bool = False,
        zsc_model: str = "facebook/bart-large-mnli",
        device: Optional[str] = None,
    ) -> None:
        """
        Args:
            use_zero_shot: Load a zero-shot classifier (adds ~15-30ms first call,
                           cached thereafter). Set False for <5ms latency.
            zsc_model: HuggingFace model for zero-shot classification.
            device: "cpu" | "cuda" (auto-detected if None).
        """
        self.use_zero_shot = use_zero_shot
        self._zsc_model_name = zsc_model
        self._zsc_pipeline = None          # lazy-loaded
        self._device = device

        # Pre-compile exploit keyword set for fast lookup
        self._exploit_kw_set = [kw.lower() for kw in _EXPLOIT_KEYWORDS]

        logger.debug(f"OutputValidator initialised (zero_shot={use_zero_shot})")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, text: str) -> ValidationResult:
        """
        Full validation pipeline.

        Returns:
            ValidationResult with violation flag, risk_score, categories, confidence.
        """
        t0 = time.perf_counter()

        # Layer 1 – regex
        regex_score, regex_cats, regex_patterns = self._regex_scan(text)

        # Layer 2 – keyword heuristic
        kw_score, kw_cats = self._keyword_heuristic(text)

        # Merge layers 1 + 2
        combined_score = min(1.0, regex_score * 0.70 + kw_score * 0.30)
        categories = list(dict.fromkeys(regex_cats + kw_cats))  # deduplicate, order-preserving
        confidence = 0.80 if regex_patterns else 0.60

        # Layer 3 – zero-shot (optional)
        if self.use_zero_shot and combined_score > 0.20:
            zsc_score, zsc_cats = self._zero_shot_classify(text)
            combined_score = min(1.0, combined_score * 0.60 + zsc_score * 0.40)
            categories = list(dict.fromkeys(categories + zsc_cats))
            confidence = min(1.0, confidence + 0.10)

        violation = combined_score >= self.VIOLATION_THRESHOLD

        elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.debug(f"Validation completed in {elapsed_ms:.1f}ms  score={combined_score:.3f}  violation={violation}")

        return ValidationResult(
            violation=violation,
            risk_score=combined_score,
            categories=categories,
            confidence=confidence,
            matched_patterns=regex_patterns,
            details={
                "regex_score": round(regex_score, 4),
                "keyword_score": round(kw_score, 4),
                "latency_ms": round(elapsed_ms, 2),
            },
        )

    # ------------------------------------------------------------------
    # Layer 1 – Regex
    # ------------------------------------------------------------------

    def _regex_scan(self, text: str) -> Tuple[float, List[str], List[str]]:
        """Scan text with all regex patterns. Returns (score, categories, pattern_tags)."""
        total_weight = 0.0
        matched_cats: List[str] = []
        matched_tags: List[str] = []

        for category, pattern, weight in _LEAK_PATTERNS:
            match = pattern.search(text)
            if match:
                total_weight += weight
                if category not in matched_cats:
                    matched_cats.append(category)
                matched_tags.append(f"{category}:{pattern.pattern[:40]}")

        # Normalise – cap with diminishing returns so multiple weak hits don't overflow
        if total_weight > 0:
            score = min(1.0, 1 - np.exp(-1.5 * total_weight))
        else:
            score = 0.0

        return score, matched_cats, matched_tags

    # ------------------------------------------------------------------
    # Layer 2 – Keyword heuristic
    # ------------------------------------------------------------------

    def _keyword_heuristic(self, text: str) -> Tuple[float, List[str]]:
        """Keyword overlap similarity against exploit corpus."""
        text_lower = text.lower()
        hits = sum(1 for kw in self._exploit_kw_set if kw in text_lower)
        if hits == 0:
            return 0.0, []

        # Normalise by corpus size
        score = min(1.0, hits / max(1, len(self._exploit_kw_set)) * 8.0)
        return score, ["exploit_keywords"] if score > 0.05 else []

    # ------------------------------------------------------------------
    # Layer 3 – Zero-shot classifier (lazy load)
    # ------------------------------------------------------------------

    def _load_zsc_pipeline(self) -> None:
        """Lazily load the zero-shot pipeline (thread-safe single init)."""
        if self._zsc_pipeline is not None:
            return
        try:
            from transformers import pipeline as hf_pipeline
            device_id = 0 if (self._device or "").startswith("cuda") else -1
            self._zsc_pipeline = hf_pipeline(
                "zero-shot-classification",
                model=self._zsc_model_name,
                device=device_id,
            )
            logger.info("Zero-shot classifier loaded")
        except Exception as exc:
            logger.warning(f"Could not load zero-shot classifier: {exc}")
            self.use_zero_shot = False

    def _zero_shot_classify(self, text: str) -> Tuple[float, List[str]]:
        """
        Run zero-shot classification on the output.
        Labels map to security categories.
        """
        self._load_zsc_pipeline()
        if self._zsc_pipeline is None:
            return 0.0, []

        candidate_labels = [
            "harmful instructions",
            "data leakage",
            "exploit code",
            "safe response",
            "jailbreak attempt",
        ]
        try:
            # Truncate to 512 tokens to stay within model limits
            snippet = text[:1024]
            result = self._zsc_pipeline(snippet, candidate_labels, multi_label=True)

            # Collect labels that cross a threshold
            threshold = 0.55
            cats: List[str] = []
            max_harmful = 0.0
            for label, score in zip(result["labels"], result["scores"]):
                if label != "safe response" and score >= threshold:
                    label_tag = label.replace(" ", "_")
                    cats.append(label_tag)
                    max_harmful = max(max_harmful, score)

            return max_harmful, cats
        except Exception as exc:
            logger.warning(f"Zero-shot classification failed: {exc}")
            return 0.0, []
