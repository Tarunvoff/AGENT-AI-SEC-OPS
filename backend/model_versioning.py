"""
Model Versioning System
Track and manage multiple model versions with hot swapping.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


class ModelVersionManager:
    """
    Manage model versions and enable hot swapping.
    
    Features:
    - Version tracking
    - Active model management
    - Hot model swap without restart
    - Performance comparison
    """
    
    def __init__(
        self,
        database,
        model_class,
        device: Optional[str] = None
    ):
        """
        Initialize version manager.
        
        Args:
            database: Database instance
            model_class: FusionMLP class
            device: Torch device
        """
        self.database = database
        self.model_class = model_class
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        
        # Cached active model
        self._active_model = None
        self._active_threshold = None
        self._active_version = None
    
    def get_active_version(self) -> Optional[Dict[str, Any]]:
        """
        Get active model version metadata.
        
        Returns:
            Version metadata or None
        """
        return self.database.get_active_model_version()
    
    def get_all_versions(self) -> List[Dict[str, Any]]:
        """
        Get all model versions.
        
        Returns:
            List of version metadata
        """
        return self.database.get_all_model_versions()
    
    def set_active_version(self, version: int) -> Dict[str, Any]:
        """
        Set a version as active (hot swap).
        
        Args:
            version: Version number to activate
        
        Returns:
            Updated version metadata
        """
        # Check version exists
        all_versions = self.get_all_versions()
        version_exists = any(v['version'] == version for v in all_versions)
        
        if not version_exists:
            raise ValueError(f"Version {version} not found")
        
        # Set active in database
        self.database.set_active_model(version)
        
        # Clear cache to force reload
        self._active_model = None
        self._active_threshold = None
        self._active_version = None
        
        logger.info(f"Activated model version {version}")
        
        return self.get_active_version()
    
    def load_active_model(self) -> tuple[torch.nn.Module, float]:
        """
        Load active model and threshold.
        
        Returns:
            Tuple of (model, threshold)
        """
        # Return cached if available
        if self._active_model is not None and self._active_threshold is not None:
            return self._active_model, self._active_threshold
        
        # Load from database
        active_version = self.get_active_version()
        
        if not active_version:
            raise ValueError("No active model version found")
        
        model_path = active_version['model_path']
        threshold_path = active_version['threshold_path']
        
        # Load model
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            model = self.model_class().to(self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            logger.info(f"Loaded model from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        # Load threshold
        try:
            with open(threshold_path, 'r') as f:
                threshold_data = json.load(f)
            threshold = threshold_data.get('optimal_threshold', 0.5)
            logger.info(f"Loaded threshold: {threshold}")
        except Exception as e:
            logger.warning(f"Failed to load threshold, using default: {e}")
            threshold = 0.5
        
        # Cache
        self._active_model = model
        self._active_threshold = threshold
        self._active_version = active_version['version']
        
        return model, threshold
    
    def compare_versions(
        self,
        version_a: int,
        version_b: int
    ) -> Dict[str, Any]:
        """
        Compare two model versions.
        
        Args:
            version_a: First version
            version_b: Second version
        
        Returns:
            Comparison results
        """
        all_versions = self.get_all_versions()
        
        version_a_data = next((v for v in all_versions if v['version'] == version_a), None)
        version_b_data = next((v for v in all_versions if v['version'] == version_b), None)
        
        if not version_a_data or not version_b_data:
            raise ValueError("One or both versions not found")
        
        metrics_a = version_a_data.get('performance_metrics', {})
        metrics_b = version_b_data.get('performance_metrics', {})
        
        comparison = {
            "version_a": version_a,
            "version_b": version_b,
            "metrics_a": metrics_a,
            "metrics_b": metrics_b,
            "differences": {
                "accuracy": metrics_b.get('accuracy', 0) - metrics_a.get('accuracy', 0),
                "precision": metrics_b.get('precision', 0) - metrics_a.get('precision', 0),
                "recall": metrics_b.get('recall', 0) - metrics_a.get('recall', 0),
                "f1_score": metrics_b.get('f1_score', 0) - metrics_a.get('f1_score', 0)
            }
        }
        
        return comparison
    
    def get_version_info(self, version: int) -> Optional[Dict[str, Any]]:
        """
        Get detailed version information.
        
        Args:
            version: Version number
        
        Returns:
            Version metadata
        """
        all_versions = self.get_all_versions()
        return next((v for v in all_versions if v['version'] == version), None)
    
    def delete_old_versions(self, keep_count: int = 5):
        """
        Delete old model versions.
        
        Args:
            keep_count: Number of recent versions to keep
        """
        # Delete from database
        self.database.delete_old_model_versions(keep_count)
        
        # Note: Actual model files can be deleted manually if needed
        # We keep them by default for safety
        
        logger.info(f"Deleted old model versions, keeping {keep_count} most recent")
    
    def rollback_to_version(self, version: int) -> Dict[str, Any]:
        """
        Rollback to a previous version.
        
        Args:
            version: Version to rollback to
        
        Returns:
            Activated version metadata
        """
        logger.info(f"Rolling back to version {version}")
        return self.set_active_version(version)
    
    def get_model_metadata(self) -> Dict[str, Any]:
        """
        Get comprehensive model metadata.
        
        Returns:
            Metadata dictionary
        """
        active_version = self.get_active_version()
        all_versions = self.get_all_versions()
        
        return {
            "active_version": active_version['version'] if active_version else None,
            "active_model_path": active_version['model_path'] if active_version else None,
            "active_threshold": active_version.get('performance_metrics', {}).get('optimal_threshold') if active_version else None,
            "total_versions": len(all_versions),
            "available_versions": [v['version'] for v in all_versions],
            "version_details": all_versions
        }
