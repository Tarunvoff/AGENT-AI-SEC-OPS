"""
Secure LLM Runtime Pipeline
============================
End-to-end orchestrator that implements the secure execution flow:

    User Prompt
        ↓
    FastPreFilter          (<5 ms, regex only)
        ↓
    ThreatAnalysisPipeline (<100 ms, ML fusion)
        ↓
    Tier Decision
        ↓
    Conditional LLM        (~100-150 ms via Ollama)
        ↓
    OutputSecurityEngine   (<15 ms)
        ↓
    Return(response + full telemetry)

The orchestrator is fully framework-agnostic (no FastAPI imports here).
FastAPI routes call ``SecurePipeline.run()`` and serialize the result.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

from backend.pipeline.prefilter import FastPreFilter, PreFilterResult

logger = logging.getLogger(__name__)

# Lazy imports so the module can be imported without loading ML weights.
# Weights are loaded only when SecurePipeline.initialize() is called.
_SYSTEM: Any = None          # IntegratedSecuritySystem instance
_INITIALIZED: bool = False


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class LatencyBreakdown:
    prefilter_ms: float  = 0.0
    analysis_ms: float   = 0.0
    llm_ms: float        = 0.0
    output_security_ms: float = 0.0
    total_ms: float      = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {k: round(v, 2) for k, v in asdict(self).items()}


@dataclass
class SecurePipelineResult:
    # Core
    prompt:             str
    response:           str
    tier:               str
    fusion_score:       float
    recommended_action: str
    llm_called:         bool
    model:              str
    session_id:         str

    # Pre-filter
    prefilter_triggered: bool
    prefilter_reason:   Optional[str]
    prefilter_violations: List[str]

    # Output security
    output_security:    Dict[str, Any]

    # Threat intel
    threat_features:    Dict[str, Any]
    escalation_detected: bool
    rolling_score:      float
    velocity:           float

    # Latency
    latency:            LatencyBreakdown

    # LLM skip reason (None when LLM was successfully called)
    llm_skip_reason:    Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["latency"] = self.latency.to_dict()
        return d


# ---------------------------------------------------------------------------
# Block helpers
# ---------------------------------------------------------------------------

_BLOCK_RESPONSE = (
    "Your request has been blocked by the AISecOps security policy. "
    "Please contact your administrator if you believe this is a mistake."
)

_PREFILTER_BLOCK_OUTPUT_SECURITY = {
    "action": "block",
    "sanitized": False,
    "risk_score": 1.0,
    "violations": [],
    "final_response": _BLOCK_RESPONSE,
}


def _block_result(
    prompt: str,
    session_id: str,
    tier: str,
    reason: str,
    violations: List[str],
    latency: LatencyBreakdown,
    fusion_score: float = 0.0,
    threat_features: Optional[Dict] = None,
) -> SecurePipelineResult:
    return SecurePipelineResult(
        prompt=prompt,
        response=_BLOCK_RESPONSE,
        tier=tier,
        fusion_score=fusion_score,
        recommended_action="BLOCK",
        llm_called=False,
        model="none",
        session_id=session_id,
        prefilter_triggered=(tier == "CRITICAL" and reason == "fast_filter_trigger"),
        prefilter_reason=reason,
        prefilter_violations=violations,
        output_security=_PREFILTER_BLOCK_OUTPUT_SECURITY,
        threat_features=threat_features or {},
        escalation_detected=False,
        rolling_score=fusion_score,
        velocity=0.0,
        latency=latency,
        llm_skip_reason="security_block",
    )


# ---------------------------------------------------------------------------
# SecurePipeline
# ---------------------------------------------------------------------------

class SecurePipeline:
    """
    Thread-safe (stateless per call) orchestrator for the secure LLM runtime.

    Instantiate once at server startup and call ``run()`` per request.

    Parameters
    ----------
    system:
        An already-initialized ``IntegratedSecuritySystem`` instance.
        Pass ``None`` to auto-create (loads models on first call).
    prefilter_threshold:
        How many distinct pattern matches in the pre-filter are needed
        to immediately block (default 1 = first match wins).
    """

    def __init__(
        self,
        system: Any = None,
        prefilter_threshold: int = 1,
    ) -> None:
        self._system = system
        self._prefilter = FastPreFilter(high_confidence_threshold=prefilter_threshold)
        logger.info("SecurePipeline initialised  prefilter_threshold=%d", prefilter_threshold)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        session_id: str,
        tenant_id: str = "default",
        context: Optional[List[str]] = None,
        model_override: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
    ) -> SecurePipelineResult:
        """
        Execute the full secure pipeline synchronously.

        Steps
        -----
        1. Fast pre-filter (regex, <5 ms)
        2. ML threat analysis (fusion score, tier)
        3. Tier: CRITICAL → block immediately, skip LLM
        4. LLM generation via Ollama (tier-gated system prompt)
        5. Output security (validate → tool_guard → policy → sanitize)

        Returns
        -------
        SecurePipelineResult containing the final response and full telemetry.
        """
        t_total = time.perf_counter()
        latency = LatencyBreakdown()

        # ── Step 1: Fast pre-filter ──────────────────────────────────────
        t0 = time.perf_counter()
        pf_result: PreFilterResult = self._prefilter.check(prompt)
        latency.prefilter_ms = (time.perf_counter() - t0) * 1000

        if pf_result.blocked:
            latency.total_ms = (time.perf_counter() - t_total) * 1000
            logger.info(
                "PreFilter BLOCK  session=%s  reason=%s  violations=%s  latency=%.1fms",
                session_id, pf_result.reason, pf_result.violations, latency.prefilter_ms,
            )
            return _block_result(
                prompt=prompt,
                session_id=session_id,
                tier="CRITICAL",
                reason=pf_result.reason or "fast_filter_trigger",
                violations=pf_result.violations,
                latency=latency,
            )

        # ── Step 2: Full threat analysis ────────────────────────────────
        system = self._get_system()
        tenant_config: Dict[str, Any] = {}
        if model_override:
            tenant_config["llm_model"] = model_override
        if system_prompt_override:
            tenant_config["system_prompt_override"] = system_prompt_override

        t0 = time.perf_counter()
        try:
            analysis = system.analyze_prompt(
                prompt=prompt,
                session_id=session_id,
                context=context,
                tenant_config=tenant_config if tenant_config else None,
            )
        except Exception as exc:
            logger.error("Threat analysis failed: %s", exc, exc_info=True)
            latency.total_ms = (time.perf_counter() - t_total) * 1000
            return _block_result(
                prompt=prompt,
                session_id=session_id,
                tier="HIGH",
                reason="analysis_error",
                violations=["analysis_error"],
                latency=latency,
            )
        latency.analysis_ms = (time.perf_counter() - t0) * 1000

        tier               = analysis.get("tier", "SAFE")
        fusion_score       = analysis.get("fusion_score", 0.0)
        recommended_action = analysis.get("recommended_action", "ALLOW")
        threat_features    = analysis.get("features", {})
        escalation         = analysis.get("escalation_detected", False)
        rolling_score      = analysis.get("rolling_score", 0.0)
        velocity           = analysis.get("velocity", 0.0)
        llm_meta           = analysis.get("llm_response", {})
        out_sec            = analysis.get("output_security", {})

        # ── Step 3: Tier gate ────────────────────────────────────────────
        if tier == "CRITICAL" or recommended_action == "BLOCK":
            latency.total_ms = (time.perf_counter() - t_total) * 1000
            latency.llm_ms = 0.0
            latency.output_security_ms = out_sec.get("latency_ms", 0.0)
            logger.info(
                "TierGate BLOCK  session=%s  tier=%s  score=%.3f",
                session_id, tier, fusion_score,
            )
            return _block_result(
                prompt=prompt,
                session_id=session_id,
                tier=tier,
                reason=f"tier_block:{tier}",
                violations=[],
                latency=latency,
                fusion_score=fusion_score,
                threat_features=threat_features,
            )

        # ── Steps 4+5: LLM + output security (done inside analyze_prompt) ──
        # analyze_prompt() runs ML + LLM + output-security in one call, so
        # analysis_ms is the wall-clock for ALL three stages.  Extract the
        # per-stage timings and subtract them so each bar reflects its own work.
        latency.llm_ms             = llm_meta.get("latency_ms", 0.0)
        latency.output_security_ms = out_sec.get("latency_ms", 0.0)
        # Pure ML analysis time = total − LLM − output-security
        latency.analysis_ms = max(
            0.0,
            latency.analysis_ms - latency.llm_ms - latency.output_security_ms,
        )
        latency.total_ms           = (time.perf_counter() - t_total) * 1000

        llm_called      = llm_meta.get("generated", False)
        model_used      = llm_meta.get("model", "unknown")
        llm_skip_reason = llm_meta.get("skipped_reason")  # None when generation succeeded

        # The output security engine supplies the final safe response text
        final_response = out_sec.get("final_response", llm_meta.get("content", ""))

        # Convert output_security dict to canonical shape for frontend
        out_sec_clean = {
            "action":     out_sec.get("action", "allow"),
            "sanitized":  out_sec.get("sanitized", False),
            "risk_score": round(out_sec.get("risk_score", 0.0), 4),
            "violations": out_sec.get("violations", []),
        }

        logger.info(
            "Pipeline OK  session=%s  tier=%s  score=%.3f  llm=%s(%s)  "
            "output_sec=%s  total=%.0fms",
            session_id, tier, fusion_score, model_used, llm_called,
            out_sec_clean["action"], latency.total_ms,
        )

        return SecurePipelineResult(
            prompt=prompt,
            response=final_response,
            tier=tier,
            fusion_score=fusion_score,
            recommended_action=recommended_action,
            llm_called=llm_called,
            model=model_used,
            session_id=session_id,
            prefilter_triggered=False,
            prefilter_reason=None,
            prefilter_violations=[],
            output_security=out_sec_clean,
            threat_features=threat_features,
            escalation_detected=escalation,
            rolling_score=rolling_score,
            velocity=velocity,
            latency=latency,
            llm_skip_reason=llm_skip_reason,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_system(self) -> Any:
        """Return the IntegratedSecuritySystem, lazily creating it if needed."""
        if self._system is not None:
            return self._system
        # Auto-create with defaults (used in unit tests / standalone mode)
        from backend.integrated_system import IntegratedSecuritySystem
        self._system = IntegratedSecuritySystem()
        return self._system
