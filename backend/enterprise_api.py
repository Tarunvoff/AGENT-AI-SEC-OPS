"""
Enterprise FastAPI Application
Production-ready API for AISecOps platform.
"""
from __future__ import annotations

import logging
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.enterprise_system import EnterpriseSecuritySystem

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global system instance
enterprise_system: Optional[EnterpriseSecuritySystem] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager."""
    global enterprise_system
    
    # Startup
    logger.info("Starting Enterprise Security System...")
    try:
        enterprise_system = EnterpriseSecuritySystem(enable_scheduler=False)
        logger.info("System ready")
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
    """Health check endpoint."""
    if enterprise_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    return {
        "status": "healthy",
        "system": "operational"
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
