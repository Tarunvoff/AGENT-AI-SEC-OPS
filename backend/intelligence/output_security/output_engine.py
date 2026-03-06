"""
Output Security Engine  –  Phase 6A Orchestrator

Executes the full output security pipeline in order:

    validator  →  tool_guard  →  policy_engine  →  sanitizer

Returns a single enriched result dict that is merged into the /analyze
API response under the ``output_security`` key.

Performance target: < 40 ms on CPU (without zero-shot classification).
CUDA acceleration used by validator's ZSC pipeline when available.

Security rules:
  - Detected secrets are NEVER written to logs in plaintext.
  - Logs reference category and risk score only.
  - Per-tenant config is respected for all decisions.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .validator import OutputValidator, ValidationResult
from .sanitizer import OutputSanitizer, SanitizedResult
from .tool_guard import ToolGuard, ToolGuardResult
from .policy_engine import (
    OutputPolicyEngine,
    OutputPolicyConfig,
    PolicyDecision,
    VERDICT_ALLOW,
    VERDICT_SANITIZE,
    VERDICT_BLOCK,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Engine result dataclass
# ---------------------------------------------------------------------------

@dataclass
class OutputSecurityResult:
    """
    Final result from the Output Security Engine.

    Attributes:
        final_response: The text that should be delivered to the user.
        risk_score:     Overall output risk (0–1).
        action:         One of "allow" | "sanitize" | "block".
        violations:     List of detected violation tags.
        sanitized:      True if the original text was modified.
        latency_ms:     Total pipeline latency in milliseconds.
        details:        Optional internal diagnostics (safe to log).
    """
    final_response: str
    risk_score: float
    action: str
    violations: List[str]
    sanitized: bool
    latency_ms: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "final_response": self.final_response,
            "risk_score": round(self.risk_score, 4),
            "action": self.action,
            "violations": self.violations,
            "sanitized": self.sanitized,
            "latency_ms": round(self.latency_ms, 2),
            "details": self.details,
        }


# ---------------------------------------------------------------------------
# OutputSecurityEngine
# ---------------------------------------------------------------------------

class OutputSecurityEngine:
    """
    Single entry-point for output-side security analysis.

    Instantiate once and call ``process()`` per LLM response.

    Args:
        use_zero_shot:      Enable the optional zero-shot NLI classifier.
        device:             "cpu" | "cuda" (auto-detected if None).
        default_policy:     Fallback policy when no tenant config provided.
        tool_strict_mode:   Force ToolGuard strict mode globally.
        observability_logger: Callable to forward sanitised events to the
                              observability layer; signature:
                              ``fn(event: dict) -> None``.
    """

    def __init__(
        self,
        use_zero_shot: bool = False,
        device: Optional[str] = None,
        default_policy: Optional[OutputPolicyConfig] = None,
        tool_strict_mode: bool = False,
        observability_logger=None,
    ) -> None:
        self._validator = OutputValidator(use_zero_shot=use_zero_shot, device=device)
        self._sanitizer = OutputSanitizer(append_notice=True)
        # ToolGuard instance is rebuilt per-request when an explicit allowed_tools set
        # is provided via tenant config; this is the default guard.
        self._default_tool_guard = ToolGuard(strict_mode=tool_strict_mode)
        self._policy_engine = OutputPolicyEngine(default_policy=default_policy)
        self._obs_logger = observability_logger

        logger.info(
            f"OutputSecurityEngine initialised  (zero_shot={use_zero_shot}, "
            f"device={device or 'auto'})"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        llm_output: str,
        tenant_config: Optional[Dict[str, Any]] = None,
        session_id: str = "unknown",
        prompt_context: Optional[str] = None,
    ) -> OutputSecurityResult:
        """
        Run the full output security pipeline.

        Args:
            llm_output:     Raw LLM-generated text.
            tenant_config:  Tenant-specific output policy dict (may be None).
            session_id:     Session ID for audit / observability.
            prompt_context: Optional original prompt (used for logging only;
                            never compared to output for leakage in this call).

        Returns:
            OutputSecurityResult with final_response, risk_score, action, …
        """
        t_start = time.perf_counter()

        # ── Resolve per-tenant policy ─────────────────────────────────
        policy_cfg = self._policy_engine.get_config(
            tenant_config.get("output_security") if tenant_config else None
        )

        # ── Instantiate tenant-aware ToolGuard ────────────────────────
        tool_guard = (
            ToolGuard(
                allowed_tools=policy_cfg.allowed_tools,
                strict_mode=policy_cfg.tool_guard_strict,
            )
            if policy_cfg.allowed_tools is not None or policy_cfg.tool_guard_strict
            else self._default_tool_guard
        )

        # ── Step 1: Validate ──────────────────────────────────────────
        validation: ValidationResult = self._validator.validate(llm_output)

        # ── Step 2: Tool guard ────────────────────────────────────────
        tool_result: ToolGuardResult = tool_guard.inspect(llm_output)

        # ── Step 3: Policy decision ───────────────────────────────────
        decision: PolicyDecision = self._policy_engine.evaluate(
            validation=validation,
            tool_guard=tool_result,
            policy=policy_cfg,
        )

        # ── Step 4: Sanitize / block ──────────────────────────────────
        san_result: SanitizedResult = self._sanitizer.sanitize(
            text=llm_output,
            validation=validation,
            action=decision.verdict,
        )

        # ── Assemble violation list ───────────────────────────────────
        violations: List[str] = list(validation.categories)
        if tool_result.blocked_tools:
            violations += [f"blocked_tool:{t}" for t in tool_result.blocked_tools]
        if tool_result.suspicious_args:
            violations += tool_result.suspicious_args

        action_str = decision.verdict  # "allow" | "sanitize" | "block"
        latency_ms = (time.perf_counter() - t_start) * 1000

        # ── Observability ─────────────────────────────────────────────
        self._emit_event(
            session_id=session_id,
            action=action_str,
            risk_score=decision.effective_risk_score,
            violations=violations,
            latency_ms=latency_ms,
            sanitized=san_result.was_modified,
        )

        # ── Build final result ────────────────────────────────────────
        return OutputSecurityResult(
            final_response=san_result.sanitized_text,
            risk_score=decision.effective_risk_score,
            action=action_str,
            violations=violations,
            sanitized=san_result.was_modified,
            latency_ms=latency_ms,
            details={
                "validation": validation.to_dict(),
                "tool_guard": tool_result.to_dict(),
                "policy_decision": decision.to_dict(),
                "sanitizer": san_result.to_dict(),
            },
        )

    # ------------------------------------------------------------------
    # Convenience alias
    # ------------------------------------------------------------------

    def __call__(self, *args, **kwargs) -> OutputSecurityResult:
        return self.process(*args, **kwargs)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _emit_event(
        self,
        session_id: str,
        action: str,
        risk_score: float,
        violations: List[str],
        latency_ms: float,
        sanitized: bool,
    ) -> None:
        """
        Forward a sanitised event to the observability layer.

        IMPORTANT: Only metadata is forwarded – never the raw output text.
        """
        event = {
            "component": "output_security",
            "session_id": session_id,
            "action": action,
            "risk_score": round(risk_score, 4),
            "violations": violations,
            "sanitized": sanitized,
            "latency_ms": round(latency_ms, 2),
        }

        # Internal debug (risk score + categories only – no text)
        if violations:
            logger.warning(
                f"[OutputSecurity] session={session_id}  action={action}  "
                f"risk={risk_score:.3f}  violations={violations}"
            )
        else:
            logger.debug(
                f"[OutputSecurity] session={session_id}  action={action}  "
                f"risk={risk_score:.3f}  ok"
            )

        if self._obs_logger is not None:
            try:
                self._obs_logger(event)
            except Exception as exc:
                logger.warning(f"Observability logger failed: {exc}")


# ---------------------------------------------------------------------------
# Module-level singleton helpers
# ---------------------------------------------------------------------------

_engine: Optional[OutputSecurityEngine] = None


def get_output_engine(
    use_zero_shot: bool = False,
    device: Optional[str] = None,
) -> OutputSecurityEngine:
    """Return (or create) a module-level singleton engine."""
    global _engine
    if _engine is None:
        _engine = OutputSecurityEngine(use_zero_shot=use_zero_shot, device=device)
    return _engine


def process_output(
    llm_output: str,
    tenant_config: Optional[Dict[str, Any]] = None,
    session_id: str = "unknown",
) -> OutputSecurityResult:
    """
    Shorthand top-level function for one-shot use.

    Example::

        from backend.intelligence.output_security import process_output
        result = process_output(llm_response, tenant_config, session_id)
    """
    return get_output_engine().process(
        llm_output=llm_output,
        tenant_config=tenant_config,
        session_id=session_id,
    )
