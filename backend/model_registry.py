"""
Model Registry - Central management for all AI models
Tracks loaded models, their status, and provides hot-reload capabilities.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Dict, Any, Optional, List
from enum import Enum
import threading

import torch
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Types of models in the system."""
    EMBEDDING_E5 = "embedding_e5"
    EMBEDDING_BGE = "embedding_bge"
    INTENT = "intent"
    SENTIMENT = "sentiment"
    FUSION = "fusion"
    TRAJECTORY = "trajectory"
    ANOMALY = "anomaly"


class ModelStatus(Enum):
    """Model loading status."""
    NOT_LOADED = "not_loaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"
    RELOADING = "reloading"


class ModelInfo:
    """Information about a loaded model."""
    
    def __init__(
        self,
        model_type: ModelType,
        model_instance: Any,
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        self.model_type = model_type
        self.model_instance = model_instance
        self.model_path = model_path
        self.device = device
        self.status = ModelStatus.LOADED
        self.loaded_at = datetime.now()
        self.last_inference_at: Optional[datetime] = None
        self.inference_count = 0
        self.total_inference_time = 0.0
        self.error_count = 0
        self.last_error: Optional[str] = None
        self._lock = threading.Lock()
    
    def record_inference(self, duration: float, success: bool = True):
        """Record inference statistics."""
        with self._lock:
            self.inference_count += 1
            self.total_inference_time += duration
            self.last_inference_at = datetime.now()
            if not success:
                self.error_count += 1
    
    def record_error(self, error_msg: str):
        """Record an error."""
        with self._lock:
            self.error_count += 1
            self.last_error = error_msg
            self.status = ModelStatus.ERROR
    
    def get_avg_inference_time(self) -> float:
        """Get average inference time in seconds."""
        if self.inference_count == 0:
            return 0.0
        return self.total_inference_time / self.inference_count
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_type": self.model_type.value,
            "status": self.status.value,
            "model_path": self.model_path,
            "device": self.device,
            "loaded_at": self.loaded_at.isoformat() if self.loaded_at else None,
            "last_inference_at": self.last_inference_at.isoformat() if self.last_inference_at else None,
            "inference_count": self.inference_count,
            "avg_inference_time_ms": self.get_avg_inference_time() * 1000,
            "total_inference_time_sec": self.total_inference_time,
            "error_count": self.error_count,
            "last_error": self.last_error
        }


class ModelRegistry:
    """
    Central registry for all AI models in the system.
    
    Features:
    - Track all loaded models
    - Monitor model performance
    - Hot-reload individual models
    - Health checks
    - Performance statistics
    """
    
    def __init__(self):
        """Initialize empty registry."""
        self._models: Dict[ModelType, ModelInfo] = {}
        self._lock = threading.RLock()
        logger.info("ModelRegistry initialized")
    
    def register(
        self,
        model_type: ModelType,
        model_instance: Any,
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ) -> None:
        """
        Register a model in the registry.
        
        Args:
            model_type: Type of model
            model_instance: Actual model object
            model_path: Path to model file (if applicable)
            device: Device model is loaded on
        """
        with self._lock:
            model_info = ModelInfo(
                model_type=model_type,
                model_instance=model_instance,
                model_path=model_path,
                device=device
            )
            self._models[model_type] = model_info
            logger.info(f"Registered {model_type.value} model (device={device})")
    
    def get_model(self, model_type: ModelType) -> Optional[Any]:
        """Get a model instance."""
        with self._lock:
            model_info = self._models.get(model_type)
            if model_info and model_info.status == ModelStatus.LOADED:
                return model_info.model_instance
            return None
    
    def get_model_info(self, model_type: ModelType) -> Optional[ModelInfo]:
        """Get model information."""
        with self._lock:
            return self._models.get(model_type)
    
    def record_inference(
        self,
        model_type: ModelType,
        duration: float,
        success: bool = True
    ) -> None:
        """Record inference statistics for a model."""
        with self._lock:
            model_info = self._models.get(model_type)
            if model_info:
                model_info.record_inference(duration, success)
    
    def record_error(self, model_type: ModelType, error_msg: str) -> None:
        """Record an error for a model."""
        with self._lock:
            model_info = self._models.get(model_type)
            if model_info:
                model_info.record_error(error_msg)
    
    def is_loaded(self, model_type: ModelType) -> bool:
        """Check if a model is loaded."""
        with self._lock:
            model_info = self._models.get(model_type)
            return model_info is not None and model_info.status == ModelStatus.LOADED
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List all registered models."""
        with self._lock:
            return [info.to_dict() for info in self._models.values()]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall registry statistics."""
        with self._lock:
            total_inferences = sum(m.inference_count for m in self._models.values())
            total_errors = sum(m.error_count for m in self._models.values())
            
            loaded_models = [m for m in self._models.values() if m.status == ModelStatus.LOADED]
            error_models = [m for m in self._models.values() if m.status == ModelStatus.ERROR]
            
            return {
                "total_models": len(self._models),
                "loaded_models": len(loaded_models),
                "error_models": len(error_models),
                "total_inferences": total_inferences,
                "total_errors": total_errors,
                "error_rate": total_errors / total_inferences if total_inferences > 0 else 0.0,
                "models": [m.to_dict() for m in self._models.values()]
            }
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on all models.
        
        Returns:
            Dictionary with health status
        """
        with self._lock:
            healthy_models = []
            unhealthy_models = []
            
            for model_type, model_info in self._models.items():
                if model_info.status == ModelStatus.LOADED:
                    # Check if model has recent errors
                    error_rate = (
                        model_info.error_count / model_info.inference_count
                        if model_info.inference_count > 0 else 0.0
                    )
                    
                    if error_rate > 0.1:  # More than 10% error rate
                        unhealthy_models.append({
                            "model_type": model_type.value,
                            "reason": f"High error rate: {error_rate:.2%}",
                            "error_count": model_info.error_count,
                            "last_error": model_info.last_error
                        })
                    else:
                        healthy_models.append(model_type.value)
                else:
                    unhealthy_models.append({
                        "model_type": model_type.value,
                        "reason": f"Status: {model_info.status.value}",
                        "last_error": model_info.last_error
                    })
            
            overall_health = "healthy" if len(unhealthy_models) == 0 else "degraded"
            
            return {
                "status": overall_health,
                "healthy_models": healthy_models,
                "unhealthy_models": unhealthy_models,
                "total_loaded": len(self._models)
            }
    
    def reload_model(self, model_type: ModelType, loader_func: callable) -> bool:
        """
        Hot-reload a specific model.
        
        Args:
            model_type: Type of model to reload
            loader_func: Function that loads and returns the model instance
            
        Returns:
            True if reload successful
        """
        with self._lock:
            model_info = self._models.get(model_type)
            if not model_info:
                logger.error(f"Cannot reload {model_type.value}: not registered")
                return False
            
            logger.info(f"Reloading {model_type.value} model...")
            model_info.status = ModelStatus.RELOADING
        
        try:
            # Call loader function outside lock
            new_model_instance = loader_func()
            
            with self._lock:
                # Update model instance
                old_instance = model_info.model_instance
                model_info.model_instance = new_model_instance
                model_info.status = ModelStatus.LOADED
                model_info.loaded_at = datetime.now()
                
                # Clear old model from memory
                if hasattr(old_instance, 'to'):
                    old_instance.to('cpu')
                del old_instance
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                logger.info(f"✓ {model_type.value} model reloaded successfully")
                return True
                
        except Exception as e:
            error_msg = f"Failed to reload {model_type.value}: {str(e)}"
            logger.error(error_msg)
            with self._lock:
                model_info.status = ModelStatus.ERROR
                model_info.last_error = error_msg
            return False
    
    def unregister(self, model_type: ModelType) -> None:
        """Unregister a model and free resources."""
        with self._lock:
            if model_type in self._models:
                model_info = self._models[model_type]
                
                # Free model from memory
                if hasattr(model_info.model_instance, 'to'):
                    model_info.model_instance.to('cpu')
                del model_info.model_instance
                
                del self._models[model_type]
                
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                logger.info(f"Unregistered {model_type.value} model")
    
    def clear_all(self) -> None:
        """Clear all models from registry."""
        with self._lock:
            for model_type in list(self._models.keys()):
                self.unregister(model_type)
            logger.info("All models cleared from registry")
