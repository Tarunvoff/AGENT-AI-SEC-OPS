"""
SQLite Database Layer
Persistent storage for tenants, feedback, drift history, and model versions.
"""
from __future__ import annotations

import sqlite3
import json
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class Database:
    """
    SQLite database manager for AISecOps platform.
    
    Tables:
    - tenants: Tenant configurations
    - feedback: User feedback for adaptive learning
    - drift_history: Drift detection results
    - model_versions: Model version tracking
    """
    
    def __init__(self, db_path: str = "data/aisecops.db"):
        """
        Initialize database.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        logger.info(f"Database initialized: {db_path}")
    
    @contextmanager
    def _get_connection(self):
        """Get database connection context manager."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()
    
    def _init_schema(self):
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Tenants table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tenants (
                    tenant_id TEXT PRIMARY KEY,
                    custom_threshold REAL,
                    custom_tier_mapping TEXT,
                    rate_limit_policy TEXT,
                    log_path TEXT,
                    created_at TEXT,
                    active INTEGER DEFAULT 1
                )
            """)
            
            # Feedback table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT,
                    session_id TEXT,
                    prompt TEXT,
                    predicted_label TEXT,
                    true_label TEXT,
                    fusion_score REAL,
                    feature_vector TEXT,
                    timestamp TEXT,
                    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
                )
            """)
            
            # Drift history table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS drift_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT,
                    timestamp TEXT,
                    kl_divergence REAL,
                    wasserstein_distance REAL,
                    drift_detected INTEGER,
                    baseline_samples INTEGER,
                    current_samples INTEGER,
                    metadata TEXT,
                    FOREIGN KEY (tenant_id) REFERENCES tenants(tenant_id)
                )
            """)
            
            # Model versions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_versions (
                    version INTEGER PRIMARY KEY,
                    model_path TEXT,
                    threshold_path TEXT,
                    created_at TEXT,
                    active INTEGER DEFAULT 0,
                    performance_metrics TEXT,
                    training_samples INTEGER,
                    metadata TEXT
                )
            """)
            
            # Indices
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_tenant ON feedback(tenant_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_timestamp ON feedback(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_drift_tenant ON drift_history(tenant_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_drift_timestamp ON drift_history(timestamp)")
            
            conn.commit()
            logger.info("Database schema initialized")
    
    # =========================================================================
    # Tenant Operations
    # =========================================================================
    
    def insert_tenant(self, tenant: Dict[str, Any]):
        """Insert new tenant."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO tenants (
                    tenant_id, custom_threshold, custom_tier_mapping,
                    rate_limit_policy, log_path, created_at, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                tenant['tenant_id'],
                tenant.get('custom_threshold'),
                json.dumps(tenant.get('custom_tier_mapping')),
                json.dumps(tenant.get('rate_limit_policy')),
                tenant['log_path'],
                tenant['created_at'],
                1 if tenant.get('active', True) else 0
            ))
    
    def get_tenant(self, tenant_id: str) -> Optional[Dict[str, Any]]:
        """Get tenant by ID."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM tenants WHERE tenant_id = ?", (tenant_id,))
            row = cursor.fetchone()
            
            if row:
                return {
                    'tenant_id': row['tenant_id'],
                    'custom_threshold': row['custom_threshold'],
                    'custom_tier_mapping': json.loads(row['custom_tier_mapping']) if row['custom_tier_mapping'] else None,
                    'rate_limit_policy': json.loads(row['rate_limit_policy']) if row['rate_limit_policy'] else None,
                    'log_path': row['log_path'],
                    'created_at': row['created_at'],
                    'active': bool(row['active'])
                }
            return None
    
    def get_all_tenants(self) -> List[Dict[str, Any]]:
        """Get all active tenants."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM tenants WHERE active = 1")
            rows = cursor.fetchall()
            
            tenants = []
            for row in rows:
                tenants.append({
                    'tenant_id': row['tenant_id'],
                    'custom_threshold': row['custom_threshold'],
                    'custom_tier_mapping': json.loads(row['custom_tier_mapping']) if row['custom_tier_mapping'] else None,
                    'rate_limit_policy': json.loads(row['rate_limit_policy']) if row['rate_limit_policy'] else None,
                    'log_path': row['log_path'],
                    'created_at': row['created_at'],
                    'active': bool(row['active'])
                })
            
            return tenants
    
    def update_tenant(self, tenant_id: str, tenant: Dict[str, Any]):
        """Update tenant configuration."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE tenants SET
                    custom_threshold = ?,
                    custom_tier_mapping = ?,
                    rate_limit_policy = ?,
                    active = ?
                WHERE tenant_id = ?
            """, (
                tenant.get('custom_threshold'),
                json.dumps(tenant.get('custom_tier_mapping')),
                json.dumps(tenant.get('rate_limit_policy')),
                1 if tenant.get('active', True) else 0,
                tenant_id
            ))
    
    # =========================================================================
    # Feedback Operations
    # =========================================================================
    
    def insert_feedback(self, feedback: Dict[str, Any]):
        """Insert feedback record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO feedback (
                    tenant_id, session_id, prompt, predicted_label, true_label,
                    fusion_score, feature_vector, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                feedback.get('tenant_id'),
                feedback['session_id'],
                feedback['prompt'],
                feedback['predicted_label'],
                feedback['true_label'],
                feedback.get('fusion_score'),
                json.dumps(feedback.get('feature_vector')),
                feedback.get('timestamp', datetime.utcnow().isoformat())
            ))
    
    def get_feedback(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 1000,
        mislabeled_only: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Get feedback records.
        
        Args:
            tenant_id: Filter by tenant (None = all)
            limit: Maximum records to return
            mislabeled_only: Only return mislabeled examples
        
        Returns:
            List of feedback records
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = "SELECT * FROM feedback"
            params = []
            
            conditions = []
            if tenant_id:
                conditions.append("tenant_id = ?")
                params.append(tenant_id)
            
            if mislabeled_only:
                conditions.append("predicted_label != true_label")
            
            if conditions:
                query += " WHERE " + " AND ".join(conditions)
            
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            feedback_list = []
            for row in rows:
                feedback_list.append({
                    'id': row['id'],
                    'tenant_id': row['tenant_id'],
                    'session_id': row['session_id'],
                    'prompt': row['prompt'],
                    'predicted_label': row['predicted_label'],
                    'true_label': row['true_label'],
                    'fusion_score': row['fusion_score'],
                    'feature_vector': json.loads(row['feature_vector']) if row['feature_vector'] else None,
                    'timestamp': row['timestamp']
                })
            
            return feedback_list
    
    # =========================================================================
    # Drift History Operations
    # =========================================================================
    
    def insert_drift_record(self, drift: Dict[str, Any]):
        """Insert drift detection record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO drift_history (
                    tenant_id, timestamp, kl_divergence, wasserstein_distance,
                    drift_detected, baseline_samples, current_samples, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                drift.get('tenant_id'),
                drift.get('timestamp', datetime.utcnow().isoformat()),
                drift['kl_divergence'],
                drift['wasserstein_distance'],
                1 if drift['drift_detected'] else 0,
                drift['baseline_samples'],
                drift['current_samples'],
                json.dumps(drift.get('metadata', {}))
            ))
    
    def get_drift_history(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Get drift detection history."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if tenant_id:
                cursor.execute("""
                    SELECT * FROM drift_history
                    WHERE tenant_id = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (tenant_id, limit))
            else:
                cursor.execute("""
                    SELECT * FROM drift_history
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (limit,))
            
            rows = cursor.fetchall()
            
            drift_list = []
            for row in rows:
                drift_list.append({
                    'id': row['id'],
                    'tenant_id': row['tenant_id'],
                    'timestamp': row['timestamp'],
                    'kl_divergence': row['kl_divergence'],
                    'wasserstein_distance': row['wasserstein_distance'],
                    'drift_detected': bool(row['drift_detected']),
                    'baseline_samples': row['baseline_samples'],
                    'current_samples': row['current_samples'],
                    'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                })
            
            return drift_list
    
    # =========================================================================
    # Model Version Operations
    # =========================================================================
    
    def insert_model_version(self, model: Dict[str, Any]):
        """Insert new model version."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO model_versions (
                    version, model_path, threshold_path, created_at, active,
                    performance_metrics, training_samples, metadata
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                model['version'],
                model['model_path'],
                model['threshold_path'],
                model.get('created_at', datetime.utcnow().isoformat()),
                1 if model.get('active', False) else 0,
                json.dumps(model.get('performance_metrics', {})),
                model.get('training_samples', 0),
                json.dumps(model.get('metadata', {}))
            ))
    
    def get_active_model_version(self) -> Optional[Dict[str, Any]]:
        """Get currently active model version."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM model_versions WHERE active = 1 LIMIT 1")
            row = cursor.fetchone()
            
            if row:
                return {
                    'version': row['version'],
                    'model_path': row['model_path'],
                    'threshold_path': row['threshold_path'],
                    'created_at': row['created_at'],
                    'active': bool(row['active']),
                    'performance_metrics': json.loads(row['performance_metrics']) if row['performance_metrics'] else {},
                    'training_samples': row['training_samples'],
                    'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                }
            return None
    
    def get_all_model_versions(self) -> List[Dict[str, Any]]:
        """Get all model versions."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM model_versions ORDER BY version DESC")
            rows = cursor.fetchall()
            
            versions = []
            for row in rows:
                versions.append({
                    'version': row['version'],
                    'model_path': row['model_path'],
                    'threshold_path': row['threshold_path'],
                    'created_at': row['created_at'],
                    'active': bool(row['active']),
                    'performance_metrics': json.loads(row['performance_metrics']) if row['performance_metrics'] else {},
                    'training_samples': row['training_samples'],
                    'metadata': json.loads(row['metadata']) if row['metadata'] else {}
                })
            
            return versions
    
    def set_active_model(self, version: int):
        """Set a model version as active (deactivates all others)."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Deactivate all
            cursor.execute("UPDATE model_versions SET active = 0")
            # Activate specified version
            cursor.execute("UPDATE model_versions SET active = 1 WHERE version = ?", (version,))
    
    def delete_old_model_versions(self, keep_count: int = 5):
        """Delete old model versions, keeping only the most recent ones."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                DELETE FROM model_versions
                WHERE version NOT IN (
                    SELECT version FROM model_versions
                    ORDER BY version DESC
                    LIMIT ?
                )
            """, (keep_count,))
