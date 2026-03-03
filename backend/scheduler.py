"""
Background Scheduler
Automated maintenance and monitoring tasks.
"""
from __future__ import annotations

import logging
from typing import Optional, Callable
from datetime import datetime
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logger = logging.getLogger(__name__)


class TaskScheduler:
    """
    Background task scheduler for AISecOps platform.
    
    Scheduled tasks:
    - Daily drift detection
    - Weekly model retraining
    - Log archival
    - Model version cleanup
    - Health checks
    """
    
    def __init__(
        self,
        drift_detector,
        feedback_store,
        dataset_builder,
        retrain_engine,
        database,
        tenant_manager
    ):
        """
        Initialize task scheduler.
        
        Args:
            drift_detector: DriftDetector instance
            feedback_store: FeedbackStore instance
            dataset_builder: DatasetBuilder instance
            retrain_engine: RetrainEngine instance
            database: Database instance
            tenant_manager: TenantManager instance
        """
        self.drift_detector = drift_detector
        self.feedback_store = feedback_store
        self.dataset_builder = dataset_builder
        self.retrain_engine = retrain_engine
        self.database = database
        self.tenant_manager = tenant_manager
        
        self.scheduler = BackgroundScheduler()
        self._jobs_registered = False
    
    def start(self):
        """Start the scheduler."""
        if not self._jobs_registered:
            self._register_jobs()
        
        if not self.scheduler.running:
            self.scheduler.start()
            logger.info("Task scheduler started")
    
    def stop(self):
        """Stop the scheduler."""
        if self.scheduler.running:
            self.scheduler.shutdown()
            logger.info("Task scheduler stopped")
    
    def _register_jobs(self):
        """Register all scheduled jobs."""
        # Daily drift scan (every day at 2 AM)
        self.scheduler.add_job(
            func=self._drift_scan_job,
            trigger=CronTrigger(hour=2, minute=0),
            id='daily_drift_scan',
            name='Daily Drift Detection',
            replace_existing=True
        )
        logger.info("Registered: Daily drift scan (2:00 AM)")
        
        # Weekly retraining (every Sunday at 3 AM)
        self.scheduler.add_job(
            func=self._retrain_job,
            trigger=CronTrigger(day_of_week='sun', hour=3, minute=0),
            id='weekly_retrain',
            name='Weekly Model Retraining',
            replace_existing=True
        )
        logger.info("Registered: Weekly retraining (Sunday 3:00 AM)")
        
        # Archive old logs (every day at 1 AM)
        self.scheduler.add_job(
            func=self._archive_logs_job,
            trigger=CronTrigger(hour=1, minute=0),
            id='daily_archive',
            name='Daily Log Archival',
            replace_existing=True
        )
        logger.info("Registered: Daily log archival (1:00 AM)")
        
        # Cleanup old models (every month on 1st at 4 AM)
        self.scheduler.add_job(
            func=self._cleanup_models_job,
            trigger=CronTrigger(day=1, hour=4, minute=0),
            id='monthly_cleanup',
            name='Monthly Model Cleanup',
            replace_existing=True
        )
        logger.info("Registered: Monthly model cleanup (1st at 4:00 AM)")
        
        # Health check (every hour)
        self.scheduler.add_job(
            func=self._health_check_job,
            trigger=IntervalTrigger(hours=1),
            id='hourly_health_check',
            name='Hourly Health Check',
            replace_existing=True
        )
        logger.info("Registered: Hourly health check")
        
        self._jobs_registered = True
    
    def _drift_scan_job(self):
        """Scan for drift in all tenants."""
        logger.info("=== Running Daily Drift Scan ===")
        
        try:
            # Scan global log
            default_log = "data/security_events.jsonl"
            if Path(default_log).exists():
                drift_result = self.drift_detector.detect_drift(
                    log_path=default_log,
                    tenant_id=None,
                    hours=24
                )
                logger.info(f"Global drift: {drift_result['drift_detected']}")
            
            # Scan per-tenant logs
            tenants = self.tenant_manager.list_tenants()
            for tenant in tenants:
                tenant_id = tenant['tenant_id']
                log_path = tenant.get('log_path', default_log)
                
                if Path(log_path).exists():
                    drift_result = self.drift_detector.detect_drift(
                        log_path=log_path,
                        tenant_id=tenant_id,
                        hours=24
                    )
                    logger.info(f"Tenant {tenant_id} drift: {drift_result['drift_detected']}")
            
            logger.info("=== Drift Scan Completed ===")
        
        except Exception as e:
            logger.error(f"Drift scan job failed: {e}")
    
    def _retrain_job(self):
        """Weekly retraining with feedback."""
        logger.info("=== Running Weekly Retraining ===")
        
        try:
            # Get all feedback
            feedback = self.feedback_store.get_feedback(limit=10000)
            
            if len(feedback) < 10:
                logger.info("Insufficient feedback for retraining")
                return
            
            # Build dataset
            dataset = self.dataset_builder.build_dataset(
                feedback_records=feedback,
                include_original=True
            )
            
            dataset_path = self.dataset_builder.output_path
            
            # Retrain model
            result = self.retrain_engine.retrain_full_pipeline(
                dataset_path=dataset_path,
                epochs=50,
                activate=False  # Don't auto-activate, require manual review
            )
            
            logger.info(f"Retraining completed: Version {result['version']}, F1={result['best_f1']:.4f}")
            logger.info("=== Retraining Completed (Not Activated) ===")
        
        except Exception as e:
            logger.error(f"Retraining job failed: {e}")
    
    def _archive_logs_job(self):
        """Archive old log files."""
        logger.info("=== Running Log Archival ===")
        
        try:
            # This is a placeholder - implement actual archival logic
            # E.g., compress logs older than 30 days
            
            archive_dir = Path("data/archives")
            archive_dir.mkdir(parents=True, exist_ok=True)
            
            # Example: Move logs to archive
            # In production, implement proper archival (compression, cloud storage, etc.)
            
            logger.info("Log archival completed")
        
        except Exception as e:
            logger.error(f"Log archival job failed: {e}")
    
    def _cleanup_models_job(self):
        """Cleanup old model versions."""
        logger.info("=== Running Model Cleanup ===")
        
        try:
            # Keep only last 5 versions
            self.database.delete_old_model_versions(keep_count=5)
            logger.info("Model cleanup completed")
        
        except Exception as e:
            logger.error(f"Model cleanup job failed: {e}")
    
    def _health_check_job(self):
        """Perform health check."""
        logger.info("Running health check...")
        
        try:
            # Check database connectivity
            self.database.get_all_tenants()
            
            # Check model availability
            self.database.get_active_model_version()
            
            logger.info("Health check passed")
        
        except Exception as e:
            logger.error(f"Health check failed: {e}")
    
    def run_job_now(self, job_id: str):
        """
        Manually trigger a job.
        
        Args:
            job_id: Job identifier
        """
        job = self.scheduler.get_job(job_id)
        if job:
            job.modify(next_run_time=datetime.now())
            logger.info(f"Triggered job: {job_id}")
        else:
            logger.warning(f"Job not found: {job_id}")
    
    def list_jobs(self) -> list:
        """
        List all scheduled jobs.
        
        Returns:
            List of job information
        """
        jobs = []
        for job in self.scheduler.get_jobs():
            jobs.append({
                "id": job.id,
                "name": job.name,
                "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
                "trigger": str(job.trigger)
            })
        return jobs
    
    def add_custom_job(
        self,
        func: Callable,
        trigger: str,
        job_id: str,
        **trigger_kwargs
    ):
        """
        Add custom scheduled job.
        
        Args:
            func: Function to execute
            trigger: Trigger type ('cron' or 'interval')
            job_id: Unique job identifier
            **trigger_kwargs: Trigger-specific parameters
        """
        if trigger == 'cron':
            trigger_obj = CronTrigger(**trigger_kwargs)
        elif trigger == 'interval':
            trigger_obj = IntervalTrigger(**trigger_kwargs)
        else:
            raise ValueError(f"Unknown trigger type: {trigger}")
        
        self.scheduler.add_job(
            func=func,
            trigger=trigger_obj,
            id=job_id,
            replace_existing=True
        )
        
        logger.info(f"Added custom job: {job_id}")
