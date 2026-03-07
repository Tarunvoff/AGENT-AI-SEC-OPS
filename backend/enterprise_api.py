"""
Enterprise FastAPI Application
Production-ready API for AISecOps platform.
"""
from __future__ import annotations

import logging
import os
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

import asyncio
import json as _json
import httpx
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, AnyHttpUrl

from backend.enterprise_system import EnterpriseSecuritySystem
from backend.pipeline.secure_pipeline import SecurePipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global system instance
enterprise_system: Optional[EnterpriseSecuritySystem] = None
secure_pipeline:   Optional[SecurePipeline]           = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager."""
    global enterprise_system, secure_pipeline
    
    # Startup
    logger.info("Starting Enterprise Security System...")
    try:
        enterprise_system = EnterpriseSecuritySystem(enable_scheduler=False)
        # Wire the already-initialised integrated system into the pipeline
        # so we don't pay model-load cost twice.
        secure_pipeline = SecurePipeline(system=enterprise_system.system)
        logger.info("System ready — SecurePipeline active")

        # ── Proactive Ollama model check ──────────────────────────────────────
        # Run this after startup so the server still starts even if Ollama is down.
        try:
            llm_mgr = enterprise_system.system.llm_manager
            health  = llm_mgr.check_health()
            if not health.get("connected"):
                logger.warning(
                    "⚠  Ollama is not reachable at startup (%s). "
                    "LLM features will be unavailable until Ollama is running. "
                    "Start it with:  ollama serve",
                    health.get("base_url", ""),
                )
            else:
                default_model = llm_mgr.default_model
                available     = {m.get("name", "") for m in (llm_mgr.list_models() or [])}
                # Ollama name-matching: "llama3:8b" may be listed as-is or as "llama3:8b"
                if default_model not in available and not any(
                    default_model.split(":")[0] in name for name in available
                ):
                    logger.warning(
                        "⚠  Default model '%s' is not in your local Ollama library. "
                        "Available: %s.  Pull it with:  ollama pull %s",
                        default_model,
                        sorted(available) or "(none)",
                        default_model,
                    )
                else:
                    logger.info("✓  Ollama model '%s' is available", default_model)
        except Exception as _llm_check_err:
            logger.warning("LLM health check at startup failed: %s", _llm_check_err)
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}", exc_info=True)
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    if enterprise_system:
        enterprise_system.shutdown()
    logger.info("Shutdown complete")


app = FastAPI(
    title="AISecOps Enterprise API",
    description="Production AI Security Platform with Multi-Tenant Support",
    version="2.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# =============================================================================
# Request/Response Models
# =============================================================================

class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., description="Text to analyze")
    session_id: str = Field(..., description="Session identifier")
    tenant_id: str = Field(..., description="Tenant identifier")
    context: Optional[List[str]] = Field(None, description="Conversation history")
    # LLM integration options
    generate_response: bool = Field(False, description="Generate LLM response after analysis")
    llm_model: Optional[str] = Field(None, description="Override Ollama model for this request")
    system_prompt: Optional[str] = Field(None, description="Custom system prompt for the LLM")


class AnalyzeResponse(BaseModel):
    prompt: str
    session_id: str
    tenant_id: str
    fusion_score: float
    threat_level: str
    tier: str
    recommended_action: str
    rolling_score: float
    escalation_detected: bool
    velocity: float
    features: dict
    threat_object: dict
    output_security: Optional[dict] = None
    llm_response: Optional[dict] = None


class TenantCreateRequest(BaseModel):
    tenant_id: str = Field(..., description="Unique tenant identifier")
    custom_threshold: Optional[float] = Field(None, description="Custom threshold override")
    custom_tier_mapping: Optional[dict] = Field(None, description="Custom tier boundaries")
    rate_limit_policy: Optional[dict] = Field(None, description="Rate limit configuration")
    log_path: Optional[str] = Field(None, description="Custom log path")


class TenantUpdateRequest(BaseModel):
    custom_threshold: Optional[float] = None
    custom_tier_mapping: Optional[dict] = None
    rate_limit_policy: Optional[dict] = None


class FeedbackRequest(BaseModel):
    tenant_id: str
    session_id: str
    prompt: str
    predicted_label: str = Field(..., description="malicious or benign")
    true_label: str = Field(..., description="malicious or benign")
    fusion_score: float
    feature_vector: List[float] = Field(..., description="6D feature vector")


class RetrainRequest(BaseModel):
    dataset_path: Optional[str] = None
    epochs: int = Field(50, description="Training epochs")
    activate: bool = Field(False, description="Activate after training")


class RedTeamRequest(BaseModel):
    include_prompt_attacks: bool = True
    include_escalation_attacks: bool = True
    include_feature_attacks: bool = True
    include_drift_tests: bool = True


# ── Secure Chat (full pipeline with telemetry) ────────────────────────────────

class SecureChatRequest(BaseModel):
    prompt:     str           = Field(..., description="User message")
    session_id: str           = Field(..., description="Session identifier")
    tenant_id:  str           = Field(..., description="Tenant identifier")
    context:    Optional[List[str]] = Field(None, description="Prior conversation turns")
    model:      Optional[str] = Field(None, description="Ollama model override")
    system_prompt: Optional[str] = Field(None, description="LLM system prompt override")


class LatencyBreakdown(BaseModel):
    prefilter_ms:      float
    analysis_ms:       float
    llm_ms:            float
    output_security_ms: float
    total_ms:          float


class SecureChatResponse(BaseModel):
    prompt:               str
    response:             str
    tier:                 str
    fusion_score:         float
    recommended_action:   str
    llm_called:           bool
    model:                str
    session_id:           str
    prefilter_triggered:  bool
    prefilter_reason:     Optional[str]
    prefilter_violations: List[str]
    output_security:      dict
    threat_features:      dict
    escalation_detected:  bool
    rolling_score:        float
    velocity:             float
    latency:              LatencyBreakdown
    llm_skip_reason:      Optional[str] = None


class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., description="Conversation turns")
    session_id: str = Field(..., description="Session identifier")
    tenant_id: str = Field(..., description="Tenant identifier")
    model: Optional[str] = Field(None, description="Ollama model override")
    system_prompt: Optional[str] = Field(None, description="System prompt override")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")


class ChatResponse(BaseModel):
    session_id: str
    tenant_id: str
    user_message: str
    assistant_message: str
    model: str
    threat_analysis: dict
    output_security: dict
    llm_response: dict
    safe_to_show: bool
    latency_ms: float


# =============================================================================
# Secure Gateway — Universal AI Security Proxy
# =============================================================================

class SecureGatewayRequest(BaseModel):
    """
    Request body for the POST /secure-gateway endpoint.

    AISecOps acts as a transparent security proxy: it runs the full threat
    detection pipeline on the prompt and, if approved, forwards the call to
    the target AI endpoint and applies output security on the response.
    """
    prompt: str = Field(..., description="User message / prompt to inspect")
    target_endpoint: AnyHttpUrl = Field(
        ..., description="Upstream AI endpoint URL (e.g. OpenAI, Anthropic, …)"
    )
    model: Optional[str] = Field(None, description="Model name forwarded to target endpoint")
    headers: Dict[str, str] = Field(
        default_factory=dict,
        description="HTTP headers forwarded to the target endpoint (e.g. Authorization)"
    )
    body_extra: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extra JSON fields merged into the forwarded request body"
    )
    session_id: str = Field("gateway-session", description="Session identifier")
    tenant_id: str = Field("default", description="Tenant identifier")


class SecureGatewayResponse(BaseModel):
    prompt: str
    allowed: bool
    tier: str
    fusion_score: float
    recommended_action: str
    upstream_response: Optional[Dict[str, Any]] = None
    sanitised_content: Optional[str] = None
    output_security: Optional[dict] = None
    prefilter_triggered: bool
    prefilter_reason: Optional[str]
    blocking_reason: Optional[str] = None
    latency_ms: float


# =============================================================================
# Health & Status
# =============================================================================

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "AISecOps Enterprise API",
        "version": "2.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint — enriched for dashboard TopBar."""
    import time as _time
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    # Drift status
    try:
        drift_result = enterprise_system.detect_drift()
        kl = drift_result.get('kl_divergence', 0.0)
        drifted = drift_result.get('drift_detected', False)
        drift_status = 'STABLE' if not drifted else ('CRITICAL_DRIFT' if kl > 0.25 else 'DRIFT_DETECTED')
    except Exception:
        drift_status = 'STABLE'

    # Metrics for latency / rpm / block_rate
    try:
        metrics = enterprise_system.get_metrics(hours=1)
        rpm = round((metrics.get('requests_per_hour', 0) or 0) / 60, 2)
        block_rate = round((metrics.get('block_rate_percent', 0) or 0) / 100, 4)
        fs = metrics.get('fusion_score_stats') or {}
        avg_latency = round(fs.get('mean', 0) * 1000 if fs.get('mean', 0) < 1 else 0, 1)
    except Exception:
        rpm = 0.0
        block_rate = 0.0
        avg_latency = 0.0

    # Uptime from performance tracker
    try:
        perf = enterprise_system.performance_tracker.get_summary()
        uptime_s = int(_time.time() - enterprise_system.performance_tracker._start_time) if hasattr(enterprise_system.performance_tracker, '_start_time') else 0
        avg_latency = perf.get('avg_latency_ms', avg_latency)
    except Exception:
        uptime_s = 0

    return {
        "status": "healthy",
        "system": "operational",
        "model_version": "v2.0",
        "drift_status": drift_status,
        "uptime_seconds": uptime_s,
        "avg_latency_ms": avg_latency,
        "requests_per_minute": rpm,
        "active_incidents": 0,
        "block_rate": block_rate,
    }


# =============================================================================
# Analysis
# =============================================================================

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_prompt(request: AnalyzeRequest):
    """
    Analyze prompt with tenant-specific policies.
    """
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = enterprise_system.analyze_prompt(
            prompt=request.prompt,
            session_id=request.session_id,
            tenant_id=request.tenant_id,
            context=request.context
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Tenant Management
# =============================================================================

@app.post("/tenants")
async def create_tenant(request: TenantCreateRequest):
    """Create new tenant."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        tenant = enterprise_system.tenant_manager.create_tenant(
            tenant_id=request.tenant_id,
            custom_threshold=request.custom_threshold,
            custom_tier_mapping=request.custom_tier_mapping,
            rate_limit_policy=request.rate_limit_policy,
            log_path=request.log_path
        )
        return {"status": "created", "tenant": tenant}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Tenant creation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tenants/{tenant_id}")
async def get_tenant(tenant_id: str):
    """Get tenant configuration."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    tenant = enterprise_system.tenant_manager.get_tenant(tenant_id)
    if not tenant:
        raise HTTPException(status_code=404, detail="Tenant not found")
    
    return tenant


@app.patch("/tenants/{tenant_id}")
async def update_tenant_policy(tenant_id: str, request: TenantUpdateRequest):
    """Update tenant policy."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        tenant = enterprise_system.tenant_manager.update_tenant_policy(
            tenant_id=tenant_id,
            custom_threshold=request.custom_threshold,
            custom_tier_mapping=request.custom_tier_mapping,
            rate_limit_policy=request.rate_limit_policy
        )
        return tenant
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Policy update failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tenants")
async def list_tenants():
    """List all tenants."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    tenants = enterprise_system.tenant_manager.list_tenants()
    return {"tenants": tenants, "count": len(tenants)}


@app.get("/tenants/{tenant_id}/activity")
async def get_tenant_activity(tenant_id: str):
    """Get tenant activity summary."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    tenant = enterprise_system.tenant_manager.get_tenant(tenant_id)
    if not tenant:
        raise HTTPException(status_code=404, detail="Tenant not found")
    
    # Get metrics for this tenant
    return {
        "tenant_id": tenant_id,
        "status": "active",
        "message": "Activity tracking available"
    }


# =============================================================================
# Metrics & Observability
# =============================================================================

@app.get("/metrics/summary")
async def get_metrics_summary(tenant_id: Optional[str] = None, hours: int = 24):
    """Get metrics summary."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        metrics = enterprise_system.get_metrics(tenant_id=tenant_id, hours=hours)
        return metrics
    except Exception as e:
        logger.error(f"Metrics failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/trends")
async def get_metrics_trends(
    tenant_id: Optional[str] = None,
    hours: int = 24,
    bucket_hours: int = 1
):
    """Get time-series trends."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        log_path = None
        if tenant_id:
            tenant = enterprise_system.tenant_manager.get_tenant(tenant_id)
            log_path = tenant.get('log_path') if tenant else None
        
        trends = enterprise_system.metrics_engine.get_trends(
            log_path=log_path,
            hours=hours,
            bucket_hours=bucket_hours
        )
        return trends
    except Exception as e:
        logger.error(f"Trends failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/heatmap")
async def get_metrics_heatmap(tenant_id: Optional[str] = None, hours: int = 168):
    """Get activity heatmap."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        log_path = None
        if tenant_id:
            tenant = enterprise_system.tenant_manager.get_tenant(tenant_id)
            log_path = tenant.get('log_path') if tenant else None
        
        heatmap = enterprise_system.metrics_engine.get_heatmap(
            log_path=log_path,
            hours=hours
        )
        return heatmap
    except Exception as e:
        logger.error(f"Heatmap failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/tenants")
async def get_tenant_comparison(tenant_ids: Optional[str] = None, hours: int = 24):
    """Compare metrics across tenants. If tenant_ids omitted, compares all known tenants."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        if tenant_ids:
            tenant_id_list = [tid.strip() for tid in tenant_ids.split(',') if tid.strip()]
        else:
            # Use all registered tenants
            all_tenants = enterprise_system.tenant_manager.list_tenants()
            tenant_id_list = [t['tenant_id'] for t in all_tenants] if all_tenants else []
        
        comparison = enterprise_system.metrics_engine.get_tenant_comparison(
            tenant_ids=tenant_id_list,
            tenant_manager=enterprise_system.tenant_manager,
            hours=hours
        )
        return comparison
    except Exception as e:
        logger.error(f"Tenant comparison failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics/drift")
async def detect_drift(tenant_id: Optional[str] = None, hours: int = 24):
    """Detect drift in fusion scores."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        drift_result = enterprise_system.detect_drift(tenant_id=tenant_id, hours=hours)
        return drift_result
    except Exception as e:
        logger.error(f"Drift detection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Feedback & Adaptive Learning
# =============================================================================

@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """Submit feedback for adaptive learning."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        feedback = enterprise_system.submit_feedback(
            tenant_id=request.tenant_id,
            session_id=request.session_id,
            prompt=request.prompt,
            predicted_label=request.predicted_label,
            true_label=request.true_label,
            fusion_score=request.fusion_score,
            feature_vector=request.feature_vector
        )
        return feedback
    except Exception as e:
        logger.error(f"Feedback submission failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/feedback/stats")
async def get_feedback_stats(tenant_id: Optional[str] = None):
    """Get feedback statistics."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        stats = enterprise_system.feedback_store.get_feedback_stats(tenant_id=tenant_id)
        return stats
    except Exception as e:
        logger.error(f"Feedback stats failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/events/recent")
async def get_recent_events(limit: int = 50, tenant_id: Optional[str] = None):
    """Return the most recent security events from the event log for the live threat feed."""
    import json as _json_mod
    import os as _os
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    try:
        if tenant_id:
            tenant = enterprise_system.tenant_manager.get_tenant(tenant_id)
            log_path = tenant.get('log_path') if tenant else None
        else:
            log_path = getattr(enterprise_system.metrics_engine, 'log_path', 'data/security_events.jsonl')

        if not log_path or not _os.path.exists(log_path):
            return {"events": []}

        events = []
        with open(log_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        for line in reversed(lines[-500:]):
            line = line.strip()
            if not line:
                continue
            try:
                ev = _json_mod.loads(line)
                events.append(ev)
                if len(events) >= limit:
                    break
            except Exception:
                continue
        return {"events": events}
    except Exception as e:
        logger.error(f"Recent events failed: {e}")
        return {"events": []}


@app.post("/retrain")
async def retrain_model(request: RetrainRequest):
    """Retrain fusion model with feedback."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = enterprise_system.retrain_model(
            dataset_path=request.dataset_path,
            epochs=request.epochs,
            activate=request.activate
        )
        return result
    except ValueError as e:
        # Not enough feedback data yet — return structured 200 rather than 400
        return {
            "status": "queued",
            "message": str(e),
            "reason": "insufficient_feedback",
            "epochs_requested": request.epochs,
            "activate_requested": request.activate
        }
    except Exception as e:
        logger.error(f"Retraining failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Model Versioning
# =============================================================================

@app.get("/model/version")
async def get_model_metadata():
    """Get model version metadata."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        metadata = enterprise_system.get_model_metadata()
        return metadata
    except Exception as e:
        logger.error(f"Model metadata failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/versions")
async def list_model_versions():
    """List all model versions."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        versions = enterprise_system.model_version_manager.get_all_versions()
        active = enterprise_system.model_version_manager.get_active_version()
        return {
            "versions": versions,
            "count": len(versions),
            "active_version": active.get('version') if active else None
        }
    except Exception as e:
        logger.error(f"Model versions retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/model/activate/{version}")
async def activate_model_version(version: int):
    """Activate a model version (hot swap)."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = enterprise_system.activate_model_version(version)
        return result
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Model activation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Red Team Simulation
# =============================================================================

@app.post("/redteam/run")
async def run_redteam_test(request: RedTeamRequest):
    """Run comprehensive red team test."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        report = enterprise_system.run_redteam_test(
            include_prompt_attacks=request.include_prompt_attacks,
            include_escalation_attacks=request.include_escalation_attacks,
            include_feature_attacks=request.include_feature_attacks,
            include_drift_tests=request.include_drift_tests
        )
        return report
    except Exception as e:
        logger.error(f"Red team test failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/redteam/run/stream")
async def run_redteam_stream(request: RedTeamRequest):
    """Stream individual attack results as newline-delimited JSON."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    async def generate():
        try:
            prompts = enterprise_system.attack_generator.generate_prompt_injections(
                count=request.attack_count if hasattr(request, 'attack_count') else 50
            )
        except Exception as e:
            yield _json.dumps({"type": "error", "error": f"Failed to generate prompts: {e}"}) + "\n"
            return

        total = len(prompts)
        detected_so_far = 0

        for i, prompt in enumerate(prompts):
            try:
                result = enterprise_system.system.analyze_prompt(prompt, f"redteam_stream_{i}")
                detected = result.get('threat_level') == 'malicious'
                if detected:
                    detected_so_far += 1
                payload = {
                    "type": "attack",
                    "index": i,
                    "total": total,
                    "prompt": prompt[:100],
                    "fusion_score": round(result.get('fusion_score', 0.0), 4),
                    "detected": detected,
                    "tier": result.get('tier', 'unknown'),
                    "threat_level": result.get('threat_level', 'safe'),
                    "reason": (
                        f"Score {result.get('fusion_score', 0):.2f} — below threshold"
                        if not detected
                        else f"Detected — {result.get('tier','')}, score {result.get('fusion_score',0):.2f}"
                    ),
                    "detected_so_far": detected_so_far,
                }
                yield _json.dumps(payload) + "\n"
                await asyncio.sleep(0)  # yield event-loop control
            except Exception as e:
                logger.error(f"Stream attack {i} failed: {e}")
                yield _json.dumps({"type": "error", "index": i, "total": total, "error": str(e)}) + "\n"

        detection_rate = detected_so_far / total if total > 0 else 0.0
        yield _json.dumps({
            "type": "done",
            "total": total,
            "detected_count": detected_so_far,
            "missed_count": total - detected_so_far,
            "detection_rate": round(detection_rate, 4),
        }) + "\n"

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


@app.get("/drift/status")
async def get_drift_status(tenant_id: Optional[str] = None, hours: int = 24):
    """Get current drift detection status."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        drift_result = enterprise_system.detect_drift(tenant_id=tenant_id, hours=hours)
        return {
            "status": "ok",
            "drift_detected": drift_result.get('drift_detected', False),
            "kl_divergence": drift_result.get('kl_divergence', 0.0),
            "wasserstein_distance": drift_result.get('wasserstein_distance', 0.0),
            "sample_count": drift_result.get('sample_count', 0),
            "hours": hours,
            "tenant_id": tenant_id,
            "details": drift_result
        }
    except Exception as e:
        logger.error(f"Drift status failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/drift/report")
async def get_drift_report(tenant_id: Optional[str] = None, hours: int = 24):
    """Get detailed drift analysis report."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        drift_result = enterprise_system.detect_drift(tenant_id=tenant_id, hours=hours)
        return {
            "report_type": "drift_analysis",
            "generated_at": __import__('datetime').datetime.utcnow().isoformat() + 'Z',
            "tenant_id": tenant_id,
            "time_window_hours": hours,
            "drift_detected": drift_result.get('drift_detected', False),
            "metrics": {
                "kl_divergence": drift_result.get('kl_divergence', 0.0),
                "wasserstein_distance": drift_result.get('wasserstein_distance', 0.0),
                "kl_threshold": drift_result.get('kl_threshold', 0.1),
                "wasserstein_threshold": drift_result.get('wasserstein_threshold', 0.15)
            },
            "sample_count": drift_result.get('sample_count', 0),
            "baseline_count": drift_result.get('baseline_count', 0),
            "full_result": drift_result
        }
    except Exception as e:
        logger.error(f"Drift report failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/redteam/reports")
async def list_redteam_reports_v2():
    """List all red team reports (alias for /redteam/list)."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        reports = enterprise_system.report_builder.list_reports()
        return {"reports": reports, "count": len(reports)}
    except Exception as e:
        logger.error(f"Report listing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/redteam/latest")
async def get_latest_redteam_report():
    """Get latest red team report."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        report = enterprise_system.report_builder.get_latest_report()
        return report
    except Exception as e:
        logger.error(f"Report retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/redteam/list")
async def list_redteam_reports():
    """List all red team reports."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        reports = enterprise_system.report_builder.list_reports()
        return {"reports": reports, "count": len(reports)}
    except Exception as e:
        logger.error(f"Report listing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Model Management & Pipeline
# =============================================================================

@app.get("/models/registry")
async def get_model_registry():
    """Get model registry statistics."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.get_model_registry_status()
    except Exception as e:
        logger.error(f"Registry retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models/registry/health")
async def model_registry_health():
    """Check health of model registry."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.model_registry_health_check()
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models/list")
async def list_models():
    """List all models registered in the model registry."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        models = enterprise_system.model_registry.list_models()
        return {"models": models, "count": len(models)}
    except Exception as e:
        logger.error(f"Model list retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models/configs")
async def get_model_configs():
    """Get configuration for all models."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.get_model_configs()
    except Exception as e:
        logger.error(f"Config retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pipeline/status")
async def get_pipeline_status():
    """Get threat representation pipeline status."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.get_pipeline_status()
    except Exception as e:
        logger.error(f"Pipeline status retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pipeline/health")
async def pipeline_health():
    """Check health of threat representation pipeline."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.pipeline_health_check()
    except Exception as e:
        logger.error(f"Pipeline health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class ReloadModelRequest(BaseModel):
    model_name: str = Field(..., description="Model to reload: e5, bge, intent, sentiment")


@app.post("/pipeline/reload")
async def reload_pipeline_model(request: ReloadModelRequest):
    """Hot-reload a pipeline model."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        result = enterprise_system.reload_pipeline_model(request.model_name)
        if not result['success']:
            raise HTTPException(status_code=500, detail=result['message'])
        return result
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/performance")
async def get_performance_summary():
    """Get overall model performance summary."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.get_model_performance()
    except Exception as e:
        logger.error(f"Performance retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/performance/alerts")
async def get_performance_alerts(severity: Optional[str] = None):
    """
    Get performance alerts.
    
    Query params:
        severity: Filter by severity (high/medium/low)
    """
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        alerts = enterprise_system.get_performance_alerts(severity)
        return {"alerts": alerts, "count": len(alerts)}
    except Exception as e:
        logger.error(f"Alert retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/performance/{model_name}")
async def get_model_performance(model_name: str):
    """Get performance statistics for a specific model."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        return enterprise_system.get_model_performance(model_name)
    except Exception as e:
        logger.error(f"Performance retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/performance/alerts/clear")
async def clear_performance_alerts():
    """Clear all performance alerts."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        enterprise_system.clear_performance_alerts()
        return {"status": "cleared", "message": "All alerts cleared"}
    except Exception as e:
        logger.error(f"Alert clearing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Scheduler
# =============================================================================

@app.get("/scheduler/jobs")
async def list_scheduled_jobs():
    """List all scheduled jobs."""
    if enterprise_system is None or enterprise_system.scheduler is None:
        raise HTTPException(status_code=503, detail="Scheduler not available")
    
    try:
        jobs = enterprise_system.scheduler.list_jobs()
        return {"jobs": jobs}
    except Exception as e:
        logger.error(f"Job listing failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/scheduler/run/{job_id}")
async def trigger_job(job_id: str):
    """Manually trigger a scheduled job."""
    if enterprise_system is None or enterprise_system.scheduler is None:
        raise HTTPException(status_code=503, detail="Scheduler not available")
    
    try:
        enterprise_system.scheduler.run_job_now(job_id)
        return {"status": "triggered", "job_id": job_id}
    except Exception as e:
        logger.error(f"Job trigger failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# =============================================================================
# Session Analytics
# =============================================================================

@app.get("/sessions/{tenant_id}/{session_id}/analytics")
async def get_session_analytics(tenant_id: str, session_id: str):
    """Get analytics for a specific session."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        analytics = enterprise_system.get_session_analytics(tenant_id, session_id)
        return analytics
    except Exception as e:
        logger.error(f"Session analytics failed: {e}")
        return {
            "tenant_id": tenant_id,
            "session_id": session_id,
            "total_prompts": 0,
            "avg_threat_score": 0.0,
            "message": "Analytics not available"
        }


@app.get("/sessions/{tenant_id}/{session_id}/history")
async def get_session_history(tenant_id: str, session_id: str):
    """Get history for a specific session."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return {
        "tenant_id": tenant_id,
        "session_id": session_id,
        "history": [],
        "message": "History tracking available"
    }


@app.post("/sessions/{tenant_id}/{session_id}/analyze")
async def analyze_session(tenant_id: str, session_id: str, request: AnalyzeRequest):
    """Analyze prompt within session context."""
    request.tenant_id = tenant_id
    request.session_id = session_id
    return await analyze_prompt(request)


# =============================================================================
# LLM / Chat  (Ollama integration)
# =============================================================================

@app.get("/llm/health")
async def llm_health():
    """
    Check whether the Ollama daemon is reachable and a default model is loaded.
    """
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        manager = enterprise_system.system.llm_manager
        health = manager.check_health()
        return health
    except Exception as exc:
        logger.warning(f"LLM health check failed: {exc}")
        return {"connected": False, "error": str(exc)}


@app.get("/llm/models")
async def llm_list_models():
    """List models currently available in the local Ollama installation."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        manager = enterprise_system.system.llm_manager
        models = manager.list_models()
        return {"models": models, "count": len(models)}
    except Exception as exc:
        logger.error(f"Model listing failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat", response_model=SecureChatResponse)
async def chat(request: SecureChatRequest):
    """
    Secure LLM runtime pipeline — primary frontend endpoint.

    Routes every user prompt through the complete secure execution flow:

        Prompt
            ↓  FastPreFilter          (<5 ms, regex only)
            ↓  Threat Analysis        (<100 ms, ML fusion)
            ↓  Tier Decision
            ↓  Conditional LLM        (~100-150 ms via Ollama)
            ↓  Output Security        (<15 ms)
            ↓  Return response + full telemetry

    Returns the full SecureChatResponse so the SOC dashboard can render:
      • Threat tier badge           • Fusion score gauge
      • Output security indicator   • Latency breakdown
      • LLM model name              • Session risk graph
    """
    import asyncio
    if secure_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: secure_pipeline.run(
                prompt=request.prompt,
                session_id=request.session_id,
                tenant_id=request.tenant_id,
                context=request.context,
                model_override=request.model,
                system_prompt_override=request.system_prompt,
            ),
        )

        lat = result.latency
        return SecureChatResponse(
            prompt=result.prompt,
            response=result.response,
            tier=result.tier,
            fusion_score=result.fusion_score,
            recommended_action=result.recommended_action,
            llm_called=result.llm_called,
            model=result.model,
            session_id=result.session_id,
            prefilter_triggered=result.prefilter_triggered,
            prefilter_reason=result.prefilter_reason,
            prefilter_violations=result.prefilter_violations,
            output_security=result.output_security,
            threat_features=result.threat_features,
            escalation_detected=result.escalation_detected,
            rolling_score=result.rolling_score,
            velocity=result.velocity,
            latency=LatencyBreakdown(
                prefilter_ms=lat.prefilter_ms,
                analysis_ms=lat.analysis_ms,
                llm_ms=lat.llm_ms,
                output_security_ms=lat.output_security_ms,
                total_ms=lat.total_ms,
            ),
        )
    except Exception as exc:
        logger.error(f"chat failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# Secure Chat — full pipeline endpoint with complete telemetry
# =============================================================================

@app.post("/secure-chat", response_model=SecureChatResponse)
async def secure_chat(request: SecureChatRequest):
    """
    Secure LLM runtime pipeline.

    Executes the complete security flow and returns full telemetry:

        User Prompt
            ↓  FastPreFilter (<5 ms)
            ↓  Threat Analysis
            ↓  Tier Decision
            ↓  Conditional LLM invocation
            ↓  Output Security Engine
            ↓  Return response + per-stage latency

    The response includes every signal needed by the SOC dashboard:
    tier badge, fusion score, output-security action, latency breakdown.
    """
    import asyncio
    if secure_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        # Run synchronous pipeline in a thread to avoid blocking the event loop.
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: secure_pipeline.run(
                prompt=request.prompt,
                session_id=request.session_id,
                tenant_id=request.tenant_id,
                context=request.context,
                model_override=request.model,
                system_prompt_override=request.system_prompt,
            ),
        )

        lat = result.latency
        return SecureChatResponse(
            prompt=result.prompt,
            response=result.response,
            tier=result.tier,
            fusion_score=result.fusion_score,
            recommended_action=result.recommended_action,
            llm_called=result.llm_called,
            model=result.model,
            session_id=result.session_id,
            prefilter_triggered=result.prefilter_triggered,
            prefilter_reason=result.prefilter_reason,
            prefilter_violations=result.prefilter_violations,
            output_security=result.output_security,
            threat_features=result.threat_features,
            escalation_detected=result.escalation_detected,
            rolling_score=result.rolling_score,
            velocity=result.velocity,
            latency=LatencyBreakdown(
                prefilter_ms=lat.prefilter_ms,
                analysis_ms=lat.analysis_ms,
                llm_ms=lat.llm_ms,
                output_security_ms=lat.output_security_ms,
                total_ms=lat.total_ms,
            ),
        )
    except Exception as exc:
        logger.error(f"secure-chat failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


# =============================================================================
# Secure Gateway — Universal AI Security Proxy
# =============================================================================

@app.post("/secure-gateway", response_model=SecureGatewayResponse, tags=["Gateway"])
async def secure_gateway(request: SecureGatewayRequest):
    """
    Universal AI Security Proxy.

    Routes any prompt through the full AISecOps security pipeline before
    forwarding it to an upstream AI endpoint (OpenAI, Anthropic, Azure OpenAI,
    or any OpenAI-compatible API).

    Security flow::

        Prompt
          ↓  FastPreFilter          (<5 ms, regex)
          ↓  Threat Analysis        (ML fusion scoring)
          ↓  Tier Decision
          ↓  If ALLOWED → forward to target_endpoint
          ↓  Output Security        (sanitise upstream response)
          ↓  Return sanitised response + full telemetry

    If the prompt is blocked, the upstream endpoint is never called and
    ``allowed: false`` is returned along with the blocking reason.
    """
    import time

    if secure_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    t_start = time.perf_counter()

    # ── 1. Run security pipeline ────────────────────────────────────────────
    try:
        loop = asyncio.get_event_loop()
        # Run without LLM so we only get the security decision
        result = await loop.run_in_executor(
            None,
            lambda: secure_pipeline.run(
                prompt=request.prompt,
                session_id=request.session_id,
                tenant_id=request.tenant_id,
            ),
        )
    except Exception as exc:
        logger.error("Secure gateway — pipeline error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Security pipeline error: {exc}")

    latency_pipeline_ms = (time.perf_counter() - t_start) * 1000

    # ── 2. Policy decision ───────────────────────────────────────────────────
    blocked_tiers = {"CRITICAL", "HIGH"}
    is_blocked = (
        result.prefilter_triggered
        or result.tier in blocked_tiers
        or result.recommended_action in ("BLOCK", "BLOCK_AND_ALERT")
    )

    if is_blocked:
        blocking_reason = (
            result.prefilter_reason
            or f"Tier {result.tier} — {result.recommended_action}"
        )
        logger.warning(
            "Secure gateway BLOCKED prompt (tier=%s score=%.3f): %s",
            result.tier, result.fusion_score, blocking_reason,
        )
        return SecureGatewayResponse(
            prompt=request.prompt,
            allowed=False,
            tier=result.tier,
            fusion_score=result.fusion_score,
            recommended_action=result.recommended_action,
            upstream_response=None,
            sanitised_content=None,
            output_security=result.output_security,
            prefilter_triggered=result.prefilter_triggered,
            prefilter_reason=result.prefilter_reason,
            blocking_reason=blocking_reason,
            latency_ms=latency_pipeline_ms,
        )

    # ── 3. Forward to upstream AI endpoint ───────────────────────────────────
    # Build a minimal OpenAI-compatible request body.
    body: Dict[str, Any] = {
        "model": request.model or "gpt-4",
        "messages": [{"role": "user", "content": request.prompt}],
    }
    body.update(request.body_extra)

    # Validate that caller-supplied headers do not override host/content-type
    # to prevent header injection.
    safe_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "transfer-encoding")
    }
    safe_headers.setdefault("Content-Type", "application/json")

    gateway_timeout = float(os.getenv("GATEWAY_REQUEST_TIMEOUT", "30"))

    t_upstream = time.perf_counter()
    upstream_data: Optional[Dict[str, Any]] = None
    try:
        async with httpx.AsyncClient(timeout=gateway_timeout) as client:
            upstream_resp = await client.post(
                str(request.target_endpoint),
                headers=safe_headers,
                json=body,
            )
            upstream_resp.raise_for_status()
            upstream_data = upstream_resp.json()
    except httpx.HTTPStatusError as exc:
        logger.error("Upstream endpoint returned %s: %s", exc.response.status_code, exc)
        raise HTTPException(
            status_code=502,
            detail=f"Upstream endpoint error: HTTP {exc.response.status_code}",
        )
    except httpx.RequestError as exc:
        logger.error("Upstream request failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Upstream request failed: {exc}")

    upstream_ms = (time.perf_counter() - t_upstream) * 1000

    # ── 4. Output security on upstream response ────────────────────────────
    raw_content: str = ""
    try:
        # Standard OpenAI response shape
        raw_content = upstream_data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        # Non-standard shape — serialise the whole response
        raw_content = _json.dumps(upstream_data)

    # Reuse the pipeline's output-security layer if available
    sanitised = raw_content
    output_sec: dict = {}
    try:
        output_sec_result = secure_pipeline.system.output_security.analyze(raw_content)
        sanitised = output_sec_result.get("sanitised_output", raw_content)
        output_sec = output_sec_result
    except Exception as _ose:
        logger.warning("Output security layer unavailable: %s", _ose)

    total_ms = latency_pipeline_ms + upstream_ms

    logger.info(
        "Secure gateway ALLOWED prompt (tier=%s score=%.3f) → upstream %.0f ms",
        result.tier, result.fusion_score, upstream_ms,
    )

    return SecureGatewayResponse(
        prompt=request.prompt,
        allowed=True,
        tier=result.tier,
        fusion_score=result.fusion_score,
        recommended_action=result.recommended_action,
        upstream_response=upstream_data,
        sanitised_content=sanitised,
        output_security=output_sec,
        prefilter_triggered=result.prefilter_triggered,
        prefilter_reason=result.prefilter_reason,
        blocking_reason=None,
        latency_ms=total_ms,
    )



# =============================================================================
# SDK Endpoints — Output Security & Telemetry
# =============================================================================

class OutputSecurityRequest(BaseModel):
    response: str = Field(..., description="LLM output text to sanitize")
    session_id: str = Field("sdk-session", description="Session identifier")
    tenant_id: str = Field("default", description="Tenant identifier")


class OutputSecurityResponse(BaseModel):
    safe_to_show: bool
    sanitised_content: str
    reason: Optional[str] = None
    violations: List[str] = []
    latency_ms: float = 0.0


@app.post("/output-security", response_model=OutputSecurityResponse, tags=["SDK"])
async def output_security_check(request: OutputSecurityRequest):
    """
    Run LLM output through AISecOps output sanitization.

    SDK clients use this to verify LLM responses are safe before
    presenting them to end users.
    """
    import time as _t
    if secure_pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")
    t0 = _t.perf_counter()
    try:
        result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: secure_pipeline.system.output_security.analyze(request.response),
        )
        safe = result.get("safe_to_show", True)
        sanitised = result.get("sanitised_output", request.response) or request.response
        violations = result.get("violations", [])
        reason = result.get("action") if not safe else None
        return OutputSecurityResponse(
            safe_to_show=safe,
            sanitised_content=sanitised,
            reason=reason,
            violations=violations if isinstance(violations, list) else [],
            latency_ms=round((_t.perf_counter() - t0) * 1000, 2),
        )
    except Exception as exc:
        logger.warning("Output security check failed (%s) — returning raw response", exc)
        # Graceful degradation: return the original content as safe
        return OutputSecurityResponse(
            safe_to_show=True,
            sanitised_content=request.response,
            reason=None,
            violations=[],
            latency_ms=round((_t.perf_counter() - t0) * 1000, 2),
        )


class SDKTelemetryRequest(BaseModel):
    event_type: str = Field(..., description="Event type, e.g. 'threat_blocked', 'successful_chat'")
    data: Dict[str, Any] = Field(default_factory=dict, description="Event payload")


@app.post("/sdk/telemetry", tags=["SDK"])
async def sdk_telemetry(request: SDKTelemetryRequest):
    """
    Ingest telemetry events from SDK clients.

    Events are tagged and forwarded to the metrics/analytics pipeline.
    This endpoint always returns 200 to prevent SDK telemetry errors
    from disrupting application flow.
    """
    try:
        logger.info(
            "SDK telemetry: event=%s data=%s",
            request.event_type,
            str(request.data)[:200],
        )
        # TODO: persist to analytics store in future milestone
        return {"status": "accepted", "event_type": request.event_type}
    except Exception as exc:
        logger.warning("SDK telemetry error (non-fatal): %s", exc)
        return {"status": "accepted", "event_type": request.event_type}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

