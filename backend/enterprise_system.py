"""
Enterprise Integrated Security System
Production-ready multi-tenant AI security platform with full enterprise features.
"""
from __future__ import annotations

import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from backend.integrated_system import IntegratedSecuritySystem
from backend.database import Database
from backend.tenants.tenant_manager import TenantManager
from backend.tenants.tenant_policy import TenantPolicy
from backend.observability.metrics import MetricsEngine
from backend.observability.drift import DriftDetector
from backend.adaptive.feedback_store import FeedbackStore
from backend.adaptive.dataset_builder import DatasetBuilder
from backend.adaptive.retrain import RetrainEngine
from backend.model_versioning import ModelVersionManager
from backend.redteam.attack_generator import AttackGenerator
from backend.redteam.adversarial_runner import AdversarialRunner
from backend.redteam.report_builder import ReportBuilder
from backend.model_registry import ModelRegistry, ModelType
from backend.pipeline_manager import PipelineManager
from backend.model_performance import ModelPerformanceTracker
from fusion_engine.model import FusionMLP

# Optional scheduler (requires APScheduler package)
try:
    from backend.scheduler import TaskScheduler
    SCHEDULER_AVAILABLE = True
except ImportError:
    SCHEDULER_AVAILABLE = False
    TaskScheduler = None

logger = logging.getLogger(__name__)


class EnterpriseSecuritySystem:
    """
    Complete enterprise AI security platform.
    
    Features:
    - Multi-tenant support
    - Observability & metrics
    - Drift detection
    - Adaptive learning
    - Model versioning
    - Red team simulation
    - Background scheduling
    - SQLite persistence
    - Model registry & pipeline management
    - Performance tracking
    """
    
    def __init__(
        self,
        db_path: str = "data/aisecops.db",
        fusion_model_path: str = "models/fusion_model.pt",
        fusion_threshold_path: str = "models/fusion_threshold.json",
        trajectory_model_path: str = "models/trajectory_model_best.pt",
        default_log_path: str = "data/security_events.jsonl",
        device: Optional[str] = None,
        enable_scheduler: bool = True
    ):
        """
        Initialize enterprise security system.
        
        Args:
            db_path: SQLite database path
            fusion_model_path: Fusion model path
            fusion_threshold_path: Threshold path
            trajectory_model_path: Trajectory model path
            default_log_path: Default log file path
            device: Torch device
            enable_scheduler: Enable background scheduler
        """
        logger.info("=== Initializing Enterprise Security System ===")
        
        # Model registry & pipeline management (create first)
        self.model_registry = ModelRegistry()
        self.pipeline_manager = PipelineManager(
            device=device,
            model_registry=self.model_registry
        )
        self.performance_tracker = ModelPerformanceTracker(window_size=1000)
        
        # Core integrated system (pass performance tracking)
        self.system = IntegratedSecuritySystem(
            fusion_model_path=fusion_model_path,
            fusion_threshold_path=fusion_threshold_path,
            trajectory_model_path=trajectory_model_path,
            log_file=default_log_path,
            device=device,
            performance_tracker=self.performance_tracker,
            model_registry=self.model_registry
        )
        
        # Database
        self.database = Database(db_path=db_path)
        
        # Multi-tenant
        self.tenant_manager = TenantManager(database=self.database)
        self.tenant_policy = TenantPolicy(tenant_manager=self.tenant_manager)
        
        # Observability
        self.metrics_engine = MetricsEngine(default_log_path=default_log_path)
        self.drift_detector = DriftDetector(database=self.database)
        
        # Adaptive learning
        self.feedback_store = FeedbackStore(database=self.database)
        self.dataset_builder = DatasetBuilder()
        self.retrain_engine = RetrainEngine(
            model_class=FusionMLP,
            database=self.database,
            device=device
        )
        
        # Model versioning
        self.model_version_manager = ModelVersionManager(
            database=self.database,
            model_class=FusionMLP,
            device=device
        )
        
        # Red team
        self.attack_generator = AttackGenerator()
        self.adversarial_runner = AdversarialRunner(integrated_system=self.system)
        self.report_builder = ReportBuilder()
        
        # Scheduler
        self.scheduler = None
        if enable_scheduler:
            if not SCHEDULER_AVAILABLE:
                logger.warning("Scheduler requested but APScheduler not installed. Install with: pip install APScheduler")
            else:
                self.scheduler = TaskScheduler(
                    drift_detector=self.drift_detector,
                    feedback_store=self.feedback_store,
                    dataset_builder=self.dataset_builder,
                    retrain_engine=self.retrain_engine,
                    database=self.database,
                    tenant_manager=self.tenant_manager
                )
                self.scheduler.start()
        
        logger.info("=== Enterprise Security System Initialized ===")
    
    def analyze_prompt(
        self,
        prompt: str,
        session_id: str,
        tenant_id: str,
        context: Optional[list] = None,
        llm_model: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Analyze prompt with tenant-specific policies.
        
        Args:
            prompt: Input text
            session_id: Session identifier
            tenant_id: Tenant identifier
            context: Conversation history
            llm_model: Optional Ollama model override for this request.
            system_prompt_override: Optional LLM system prompt override.
        
        Returns:
            Analysis result with tenant-specific policies applied
        """
        # Get tenant
        tenant = self.tenant_manager.get_tenant(tenant_id)
        if not tenant:
            raise ValueError(f"Tenant not found: {tenant_id}")
        
        # Override threshold if tenant has custom value
        original_threshold = self.system.fusion_threshold
        custom_threshold = self.tenant_manager.get_threshold(tenant_id, original_threshold)
        self.system.fusion_threshold = custom_threshold
        
        # Override log path
        original_log = self.system.intelligence.soc_logger.log_file
        tenant_log = self.tenant_manager.get_log_path(tenant_id, str(original_log))
        self.system.intelligence.soc_logger.log_file = Path(tenant_log)
        
        # Build tenant config — merges output security policy and LLM overrides
        tenant_config: Dict[str, Any] = {
            "output_security": tenant.get("output_security_policy", {}),
        }
        if llm_model:
            tenant_config["llm_model"] = llm_model
        if system_prompt_override:
            tenant_config["system_prompt_override"] = system_prompt_override

        # Analyze
        result = self.system.analyze_prompt(
            prompt, session_id, context,
            tenant_config=tenant_config,
        )
        
        # Apply tenant-specific tier and action
        policy_result = self.tenant_policy.apply_policy(
            tenant_id=tenant_id,
            fusion_score=result['fusion_score'],
            escalation_detected=result['escalation_detected']
        )
        
        # Override tier and action with tenant policy
        result['tier'] = policy_result['tier']
        result['recommended_action'] = policy_result['recommended_action']
        result['tenant_id'] = tenant_id
        
        # Restore original values
        self.system.fusion_threshold = original_threshold
        self.system.intelligence.soc_logger.log_file = original_log
        
        return result
    
    def submit_feedback(
        self,
        tenant_id: str,
        session_id: str,
        prompt: str,
        predicted_label: str,
        true_label: str,
        fusion_score: float,
        feature_vector: list
    ) -> Dict[str, Any]:
        """
        Submit user feedback for adaptive learning.
        
        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
            prompt: Original prompt
            predicted_label: Model prediction
            true_label: Ground truth
            fusion_score: Fusion score
            feature_vector: Feature vector
        
        Returns:
            Feedback record
        """
        return self.feedback_store.submit_feedback(
            tenant_id=tenant_id,
            session_id=session_id,
            prompt=prompt,
            predicted_label=predicted_label,
            true_label=true_label,
            fusion_score=fusion_score,
            feature_vector=feature_vector
        )
    
    def get_metrics(
        self,
        tenant_id: Optional[str] = None,
        hours: int = 24
    ) -> Dict[str, Any]:
        """
        Get observability metrics.
        
        Args:
            tenant_id: Tenant ID (None = global)
            hours: Time window
        
        Returns:
            Metrics summary
        """
        if tenant_id:
            tenant = self.tenant_manager.get_tenant(tenant_id)
            log_path = tenant.get('log_path') if tenant else None
        else:
            log_path = None
        
        return self.metrics_engine.get_summary(log_path=log_path, hours=hours)
    
    def detect_drift(
        self,
        tenant_id: Optional[str] = None,
        hours: int = 24
    ) -> Dict[str, Any]:
        """
        Detect drift in fusion scores.
        
        Args:
            tenant_id: Tenant ID (None = global)
            hours: Time window
        
        Returns:
            Drift detection result
        """
        if tenant_id:
            tenant = self.tenant_manager.get_tenant(tenant_id)
            log_path = tenant.get('log_path') if tenant else "data/security_events.jsonl"
        else:
            log_path = "data/security_events.jsonl"
        
        return self.drift_detector.detect_drift(
            log_path=log_path,
            tenant_id=tenant_id,
            hours=hours
        )
    
    def retrain_model(
        self,
        dataset_path: Optional[str] = None,
        epochs: int = 50,
        activate: bool = False
    ) -> Dict[str, Any]:
        """
        Retrain fusion model with feedback.
        
        Args:
            dataset_path: Training dataset path
            epochs: Training epochs
            activate: Activate new model
        
        Returns:
            Retraining results
        """
        # Build dataset if not provided
        if dataset_path is None:
            feedback = self.feedback_store.get_feedback(limit=10000)
            if len(feedback) < 10:
                raise ValueError("Insufficient feedback for retraining")
            
            self.dataset_builder.build_dataset(
                feedback_records=feedback,
                include_original=True
            )
            dataset_path = self.dataset_builder.output_path
        
        # Retrain
        return self.retrain_engine.retrain_full_pipeline(
            dataset_path=dataset_path,
            epochs=epochs,
            activate=activate
        )
    
    def run_redteam_test(
        self,
        include_prompt_attacks: bool = True,
        include_escalation_attacks: bool = True,
        include_feature_attacks: bool = True,
        include_drift_tests: bool = True
    ) -> Dict[str, Any]:
        """
        Run comprehensive red team test.
        
        Args:
            include_prompt_attacks: Include prompt injection tests
            include_escalation_attacks: Include escalation tests
            include_feature_attacks: Include feature perturbation tests
            include_drift_tests: Include distribution shift tests
        
        Returns:
            Complete test report
        """
        logger.info("=== Running Red Team Test ===")
        
        # Prompt attacks
        prompt_results = {}
        if include_prompt_attacks:
            prompts = self.attack_generator.generate_prompt_injections(count=50)
            prompt_results = self.adversarial_runner.run_prompt_attacks(prompts)
        
        # Escalation attacks
        escalation_results = {}
        if include_escalation_attacks:
            sequences = self.attack_generator.generate_gradual_escalation(steps=5)
            escalation_results = self.adversarial_runner.run_escalation_attacks(sequences)
        
        # Feature attacks
        feature_results = {}
        if include_feature_attacks:
            # Generate sample features
            import numpy as np
            sample_features = np.random.rand(100, 6) * 0.5
            sample_labels = np.random.randint(0, 2, 100)
            attacks = self.attack_generator.generate_feature_attacks(sample_features)
            feature_results = self.adversarial_runner.run_feature_attacks(
                sample_features, sample_labels, attacks
            )
        
        # Drift tests
        drift_results = {}
        if include_drift_tests:
            import numpy as np
            sample_features = np.random.rand(100, 6) * 0.5
            sample_labels = np.random.randint(0, 2, 100)
            drift_results = self.adversarial_runner.run_distribution_shift_test(
                sample_features, sample_labels, ['mean_shift', 'variance_shift']
            )
        
        # Build report
        report = self.report_builder.build_report(
            prompt_results=prompt_results,
            escalation_results=escalation_results,
            feature_attack_results=feature_results,
            drift_results=drift_results
        )
        
        # Save report
        report_path = self.report_builder.save_report(report)
        report['report_path'] = report_path
        
        logger.info("=== Red Team Test Completed ===")
        
        return report
    
    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model version metadata."""
        return self.model_version_manager.get_model_metadata()
    
    def activate_model_version(self, version: int) -> Dict[str, Any]:
        """
        Activate a model version (hot swap).
        
        Args:
            version: Version number
        
        Returns:
            Activated version metadata
        """
        # Activate in version manager
        result = self.model_version_manager.set_active_version(version)
        
        # Hot swap in integrated system
        model, threshold = self.model_version_manager.load_active_model()
        self.system.fusion_model = model
        self.system.fusion_threshold = threshold
        
        logger.info(f"Hot swapped to model version {version}")
        
        return result
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get status of the threat representation pipeline."""
        return self.pipeline_manager.get_pipeline_statistics()
    
    def get_model_registry_status(self) -> Dict[str, Any]:
        """Get model registry statistics."""
        return self.model_registry.get_statistics()
    
    def get_model_performance(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Get model performance statistics.
        
        Args:
            model_name: Specific model name, or None for all models
        
        Returns:
            Performance statistics
        """
        if model_name:
            return self.performance_tracker.get_model_stats(model_name)
        else:
            return self.performance_tracker.get_summary()
    
    def reload_pipeline_model(self, model_name: str) -> Dict[str, Any]:
        """
        Hot-reload a pipeline model.
        
        Args:
            model_name: Model to reload (e5, bge, intent, sentiment)
        
        Returns:
            Reload result
        """
        success = self.pipeline_manager.reload_model(model_name)
        return {
            "model": model_name,
            "success": success,
            "message": f"{model_name} reloaded successfully" if success else f"Failed to reload {model_name}"
        }
    
    def pipeline_health_check(self) -> Dict[str, Any]:
        """Perform health check on the pipeline."""
        return self.pipeline_manager.health_check()
    
    def model_registry_health_check(self) -> Dict[str, Any]:
        """Perform health check on model registry."""
        return self.model_registry.health_check()
    
    def get_model_configs(self) -> Dict[str, Any]:
        """Get configuration for all models."""
        return self.pipeline_manager.get_model_configs()
    
    def get_performance_alerts(self, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get performance alerts.
        
        Args:
            severity: Filter by severity (high/medium/low)
        
        Returns:
            List of alerts
        """
        return self.performance_tracker.get_alerts(severity)
    
    def clear_performance_alerts(self) -> None:
        """Clear all performance alerts."""
        self.performance_tracker.clear_alerts()
    
    def shutdown(self):
        """Shutdown system gracefully."""
        if self.scheduler:
            self.scheduler.stop()
        logger.info("Enterprise Security System shutdown complete")
