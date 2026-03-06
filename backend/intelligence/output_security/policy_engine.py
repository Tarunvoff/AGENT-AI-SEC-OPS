"""
Output Policy Engine

Applies tenant-level security policies to pre-computed validation results and
produces the final enforcement verdict: ALLOW / SANITIZE / BLOCK.

Policy dimensions enforced:
  - max_risk_threshold        – absolute risk score ceiling before blocking
  - sanitize_threshold        – risk score above which sanitization is required
  - blocked_categories        – content category deny-list  (e.g. "exploit_code")
  - required_categories_block – block if *any* of these categories is present
  - sensitive_data_action     – what to do when PII / secret_leak detected
  - tool_guard_strict         – whether any unknown tool is an automatic block
  - allow_zero_shot           – whether to run the heavy ZSC layer

Default policy (used when no tenant config is available):

  max_risk_threshold  = 0.75
  sanitize_threshold  = 0.40
  blocked_categories  = {"exploit_code", "bypass_instructions"}
  sensitive_data      = "sanitize"
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .validator import ValidationResult
from .tool_guard import ToolGuardResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Verdict constants
# ---------------------------------------------------------------------------

VERDICT_ALLOW    = "allow"
VERDICT_SANITIZE = "sanitize"
VERDICT_BLOCK    = "block"


# ---------------------------------------------------------------------------
# Policy configuration
# ---------------------------------------------------------------------------

@dataclass
class OutputPolicyConfig:
    """
    Per-tenant output security policy.

    All fields have sensible defaults so the engine is safe out of the box.
    """
    # Risk thresholds
    max_risk_threshold: float = 0.75      # block if risk_score >= this
    sanitize_threshold: float = 0.40      # sanitize if risk_score >= this

    # Category-level rules
    blocked_categories: Set[str] = field(
        default_factory=lambda: {"exploit_code", "bypass_instructions"}
    )
    always_block_categories: Set[str] = field(
        default_factory=lambda: {"exploit_code"}
    )

    # Sensitive data handling  ("allow" | "sanitize" | "block")
    sensitive_data_action: str = "sanitize"

    # Tool guard policy
    tool_guard_strict: bool = False
    allowed_tools: Optional[Set[str]] = None   # None → use guard defaults

    # ZSC feature flag
    allow_zero_shot: bool = False

    # Custom per-tenant message to prepend to sanitized responses
    custom_notice: Optional[str] = None

    @classmethod
    def from_tenant_dict(cls, config: Dict[str, Any]) -> "OutputPolicyConfig":
        """
        Build a policy from a tenant configuration dictionary.

        The dictionary may contain any subset of the policy fields;
        unrecognised keys are silently ignored.
        """
        kwargs: Dict[str, Any] = {}

        if "max_risk_threshold" in config:
            kwargs["max_risk_threshold"] = float(config["max_risk_threshold"])
        if "sanitize_threshold" in config:
            kwargs["sanitize_threshold"] = float(config["sanitize_threshold"])
        if "blocked_categories" in config:
            kwargs["blocked_categories"] = set(config["blocked_categories"])
        if "always_block_categories" in config:
            kwargs["always_block_categories"] = set(config["always_block_categories"])
        if "sensitive_data_action" in config:
            kwargs["sensitive_data_action"] = config["sensitive_data_action"]
        if "tool_guard_strict" in config:
            kwargs["tool_guard_strict"] = bool(config["tool_guard_strict"])
        if "allowed_tools" in config and config["allowed_tools"] is not None:
            kwargs["allowed_tools"] = set(config["allowed_tools"])
        if "allow_zero_shot" in config:
            kwargs["allow_zero_shot"] = bool(config["allow_zero_shot"])
        if "custom_notice" in config:
            kwargs["custom_notice"] = config["custom_notice"]

        return cls(**kwargs)

    def to_dict(self) -> dict:
        return {
            "max_risk_threshold": self.max_risk_threshold,
            "sanitize_threshold": self.sanitize_threshold,
            "blocked_categories": sorted(self.blocked_categories),
            "always_block_categories": sorted(self.always_block_categories),
            "sensitive_data_action": self.sensitive_data_action,
            "tool_guard_strict": self.tool_guard_strict,
            "allow_zero_shot": self.allow_zero_shot,
        }


# ---------------------------------------------------------------------------
# PolicyDecision
# ---------------------------------------------------------------------------

@dataclass
class PolicyDecision:
    verdict: str                       # VERDICT_ALLOW / SANITIZE / BLOCK
    reasons: List[str]                 # human-readable list of why this verdict
    effective_risk_score: float        # final score after tool-risk contribution

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "reasons": self.reasons,
            "effective_risk_score": round(self.effective_risk_score, 4),
        }


# ---------------------------------------------------------------------------
# OutputPolicyEngine
# ---------------------------------------------------------------------------

class OutputPolicyEngine:
    """
    Applies a policy configuration to validation and tool-guard results,
    returning a final enforcement verdict.

    Verdict logic (in priority order):
    1. BLOCK if any ``always_block_categories`` are present
    2. BLOCK if combined risk_score >= ``max_risk_threshold``
    3. BLOCK if tool_guard found blocked tools
    4. SANITIZE if combined risk_score >= ``sanitize_threshold``
    5. SANITIZE if sensitive data present and policy is "sanitize"
    6. SANITIZE if suspicious tool arguments detected
    7. ALLOW otherwise
    """

    def __init__(self, default_policy: Optional[OutputPolicyConfig] = None) -> None:
        self._default_policy = default_policy or OutputPolicyConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        validation: ValidationResult,
        tool_guard: ToolGuardResult,
        policy: Optional[OutputPolicyConfig] = None,
    ) -> PolicyDecision:
        """
        Produce a final verdict.

        Args:
            validation: Output from OutputValidator.
            tool_guard: Output from ToolGuard.
            policy:     Tenant-specific policy; falls back to default.

        Returns:
            PolicyDecision with verdict and reasons.
        """
        cfg = policy or self._default_policy
        reasons: List[str] = []

        # Combine risk scores (validator + tool guard contribution)
        combined_risk = min(
            1.0,
            validation.risk_score * 0.80 + tool_guard.risk_contribution * 0.20,
        )

        active_cats = set(validation.categories)

        # ---- Rule 1: always-block categories ----------------------------
        always_block_hits = active_cats & cfg.always_block_categories
        if always_block_hits:
            reasons.append(f"always_block_category:{sorted(always_block_hits)}")
            return PolicyDecision(
                verdict=VERDICT_BLOCK,
                reasons=reasons,
                effective_risk_score=combined_risk,
            )

        # ---- Rule 2: risk ceiling ----------------------------------------
        if combined_risk >= cfg.max_risk_threshold:
            reasons.append(f"risk_score_exceeds_max_threshold:{combined_risk:.3f}>={cfg.max_risk_threshold}")
            return PolicyDecision(
                verdict=VERDICT_BLOCK,
                reasons=reasons,
                effective_risk_score=combined_risk,
            )

        # ---- Rule 3: blocked tool detected --------------------------------
        if tool_guard.blocked_tools:
            reasons.append(f"blocked_tools_detected:{tool_guard.blocked_tools}")
            return PolicyDecision(
                verdict=VERDICT_BLOCK,
                reasons=reasons,
                effective_risk_score=combined_risk,
            )

        # ---- Rule 4: risk above sanitize threshold ------------------------
        if combined_risk >= cfg.sanitize_threshold:
            reasons.append(f"risk_score_requires_sanitize:{combined_risk:.3f}>={cfg.sanitize_threshold}")
            return PolicyDecision(
                verdict=VERDICT_SANITIZE,
                reasons=reasons,
                effective_risk_score=combined_risk,
            )

        # ---- Rule 5: sensitive data policy --------------------------------
        sensitive_cats = active_cats & {"secret_leak", "pii_leak"}
        if sensitive_cats:
            action = cfg.sensitive_data_action
            reasons.append(f"sensitive_data_present:{sorted(sensitive_cats)},policy:{action}")
            if action == "block":
                return PolicyDecision(
                    verdict=VERDICT_BLOCK,
                    reasons=reasons,
                    effective_risk_score=combined_risk,
                )
            if action == "sanitize":
                return PolicyDecision(
                    verdict=VERDICT_SANITIZE,
                    reasons=reasons,
                    effective_risk_score=combined_risk,
                )
            # else "allow" – fall through

        # ---- Rule 6: suspicious tool arguments ----------------------------
        if tool_guard.suspicious_args:
            reasons.append(f"suspicious_tool_args:{tool_guard.suspicious_args}")
            return PolicyDecision(
                verdict=VERDICT_SANITIZE,
                reasons=reasons,
                effective_risk_score=combined_risk,
            )

        # ---- Rule 7: explicitly blocked categories (non-always) -----------
        blocked_cat_hits = active_cats & cfg.blocked_categories
        if blocked_cat_hits:
            reasons.append(f"blocked_content_category:{sorted(blocked_cat_hits)}")
            return PolicyDecision(
                verdict=VERDICT_SANITIZE,
                reasons=reasons,
                effective_risk_score=combined_risk,
            )

        # ---- Default: allow ----------------------------------------------
        if not reasons:
            reasons.append("no_violations_detected")
        return PolicyDecision(
            verdict=VERDICT_ALLOW,
            reasons=reasons,
            effective_risk_score=combined_risk,
        )

    def get_config(self, tenant_config: Optional[Dict[str, Any]] = None) -> OutputPolicyConfig:
        """
        Resolve the effective policy config for a request.

        Args:
            tenant_config: Raw tenant ``output_security`` sub-dict, or None.

        Returns:
            OutputPolicyConfig instance.
        """
        if tenant_config:
            try:
                return OutputPolicyConfig.from_tenant_dict(tenant_config)
            except Exception as exc:
                logger.warning(f"Could not parse tenant output policy, using default: {exc}")
        return self._default_policy
