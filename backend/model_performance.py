"""
Model Performance Tracker - Monitor and analyze model performance
Tracks inference times, accuracy, and resource usage.
"""
from __future__ import annotations

import logging
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from collections import deque
import threading
import time

logger = logging.getLogger(__name__)


class PerformanceMetrics:
    """Performance metrics for a time window."""
    
    def __init__(self, window_size: int = 1000):
        """
        Initialize performance metrics.
        
        Args:
            window_size: Number of recent datapoints to track
        """
        self.window_size = window_size
        self.inference_times = deque(maxlen=window_size)
        self.error_flags = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        self._lock = threading.Lock()
    
    def record(self, inference_time: float, success: bool = True) -> None:
        """Record an inference."""
        with self._lock:
            self.inference_times.append(inference_time)
            self.error_flags.append(not success)
            self.timestamps.append(datetime.now())
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics for the window."""
        with self._lock:
            if len(self.inference_times) == 0:
                return {
                    "count": 0,
                    "avg_time_ms": 0.0,
                    "min_time_ms": 0.0,
                    "max_time_ms": 0.0,
                    "p50_time_ms": 0.0,
                    "p95_time_ms": 0.0,
                    "p99_time_ms": 0.0,
                    "error_rate": 0.0,
                    "throughput_per_sec": 0.0
                }
            
            times_list = list(self.inference_times)
            times_list_ms = [t * 1000 for t in times_list]
            sorted_times = sorted(times_list_ms)
            
            # Calculate percentiles
            n = len(sorted_times)
            p50_idx = int(n * 0.50)
            p95_idx = int(n * 0.95)
            p99_idx = int(n * 0.99)
            
            # Calculate throughput
            if len(self.timestamps) >= 2:
                time_span = (self.timestamps[-1] - self.timestamps[0]).total_seconds()
                throughput = len(self.timestamps) / time_span if time_span > 0 else 0.0
            else:
                throughput = 0.0
            
            return {
                "count": len(times_list),
                "avg_time_ms": sum(times_list_ms) / len(times_list_ms),
                "min_time_ms": min(times_list_ms),
                "max_time_ms": max(times_list_ms),
                "p50_time_ms": sorted_times[p50_idx],
                "p95_time_ms": sorted_times[p95_idx],
                "p99_time_ms": sorted_times[p99_idx],
                "error_rate": sum(self.error_flags) / len(self.error_flags),
                "throughput_per_sec": throughput
            }
    
    def get_recent_trend(self, minutes: int = 5) -> Dict[str, Any]:
        """Get performance trend for recent time window."""
        with self._lock:
            if len(self.timestamps) == 0:
                return {"count": 0, "avg_time_ms": 0.0}
            
            cutoff = datetime.now() - timedelta(minutes=minutes)
            
            recent_times = []
            for i, ts in enumerate(self.timestamps):
                if ts >= cutoff:
                    recent_times.append(self.inference_times[i] * 1000)
            
            if len(recent_times) == 0:
                return {"count": 0, "avg_time_ms": 0.0}
            
            return {
                "count": len(recent_times),
                "avg_time_ms": sum(recent_times) / len(recent_times),
                "min_time_ms": min(recent_times),
                "max_time_ms": max(recent_times)
            }


class ModelPerformanceTracker:
    """
    Track performance of all models in the system.
    
    Features:
    - Per-model performance metrics
    - Time-window analysis
    - Anomaly detection
    - Performance alerts
    """
    
    def __init__(self, window_size: int = 1000):
        """
        Initialize performance tracker.
        
        Args:
            window_size: Number of recent datapoints to track per model
        """
        self.window_size = window_size
        self._metrics: Dict[str, PerformanceMetrics] = {}
        self._lock = threading.RLock()
        self.alerts: List[Dict[str, Any]] = []
        
        # Performance thresholds (ms)
        self.latency_thresholds = {
            "embedding": 500,  # 500ms for embedding models
            "intent": 1000,    # 1s for intent classification
            "sentiment": 500,  # 500ms for sentiment
            "fusion": 100,     # 100ms for fusion model
            "trajectory": 200, # 200ms for trajectory
            "anomaly": 50      # 50ms for anomaly detection
        }
        
        logger.info("ModelPerformanceTracker initialized")
    
    def get_or_create_metrics(self, model_name: str) -> PerformanceMetrics:
        """Get or create metrics object for a model."""
        with self._lock:
            if model_name not in self._metrics:
                self._metrics[model_name] = PerformanceMetrics(self.window_size)
            return self._metrics[model_name]
    
    def record_inference(
        self,
        model_name: str,
        inference_time: float,
        success: bool = True
    ) -> None:
        """
        Record an inference for a model.
        
        Args:
            model_name: Name of the model
            inference_time: Inference duration in seconds
            success: Whether inference succeeded
        """
        metrics = self.get_or_create_metrics(model_name)
        metrics.record(inference_time, success)
        
        # Check for performance issues
        self._check_performance_alert(model_name, inference_time * 1000)
    
    def _check_performance_alert(self, model_name: str, latency_ms: float) -> None:
        """Check if latency exceeds threshold and create alert."""
        # Determine model type
        model_type = "embedding" if "embedding" in model_name.lower() else model_name.lower()
        threshold = self.latency_thresholds.get(model_type, 1000)
        
        if latency_ms > threshold * 2:  # Alert if 2x over threshold
            alert = {
                "timestamp": datetime.now().isoformat(),
                "model": model_name,
                "severity": "high",
                "message": f"High latency detected: {latency_ms:.1f}ms (threshold: {threshold}ms)",
                "latency_ms": latency_ms,
                "threshold_ms": threshold
            }
            
            with self._lock:
                self.alerts.append(alert)
                # Keep only last 100 alerts
                if len(self.alerts) > 100:
                    self.alerts = self.alerts[-100:]
            
            logger.warning(f"⚠️ {alert['message']}")
    
    def get_model_stats(self, model_name: str) -> Dict[str, Any]:
        """Get statistics for a specific model."""
        metrics = self.get_or_create_metrics(model_name)
        return metrics.get_stats()
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all tracked models."""
        with self._lock:
            return {
                model_name: metrics.get_stats()
                for model_name, metrics in self._metrics.items()
            }
    
    def get_recent_trends(self, minutes: int = 5) -> Dict[str, Dict[str, Any]]:
        """Get recent performance trends for all models."""
        with self._lock:
            return {
                model_name: metrics.get_recent_trend(minutes)
                for model_name, metrics in self._metrics.items()
            }
    
    def get_alerts(self, severity: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Get performance alerts.
        
        Args:
            severity: Filter by severity (high/medium/low), None for all
            
        Returns:
            List of alerts
        """
        with self._lock:
            if severity:
                return [a for a in self.alerts if a['severity'] == severity]
            return list(self.alerts)
    
    def clear_alerts(self) -> None:
        """Clear all alerts."""
        with self._lock:
            self.alerts.clear()
            logger.info("Performance alerts cleared")
    
    def get_summary(self) -> Dict[str, Any]:
        """Get overall performance summary."""
        all_stats = self.get_all_stats()
        
        total_calls = sum(stats['count'] for stats in all_stats.values())
        avg_latency = (
            sum(stats['avg_time_ms'] * stats['count'] for stats in all_stats.values()) / total_calls
            if total_calls > 0 else 0.0
        )
        total_errors = sum(
            int(stats['error_rate'] * stats['count'])
            for stats in all_stats.values()
        )
        overall_error_rate = total_errors / total_calls if total_calls > 0 else 0.0
        
        # Find slowest model
        slowest_model = None
        max_latency = 0.0
        for model_name, stats in all_stats.items():
            if stats['count'] > 0 and stats['avg_time_ms'] > max_latency:
                max_latency = stats['avg_time_ms']
                slowest_model = model_name
        
        return {
            "total_inferences": total_calls,
            "avg_latency_ms": avg_latency,
            "total_errors": total_errors,
            "error_rate": overall_error_rate,
            "models_tracked": len(all_stats),
            "slowest_model": slowest_model,
            "slowest_model_latency_ms": max_latency,
            "active_alerts": len(self.alerts),
            "models": all_stats
        }
    
    def reset_stats(self, model_name: Optional[str] = None) -> None:
        """
        Reset statistics.
        
        Args:
            model_name: Reset specific model, or None for all models
        """
        with self._lock:
            if model_name:
                if model_name in self._metrics:
                    self._metrics[model_name] = PerformanceMetrics(self.window_size)
                    logger.info(f"Reset stats for {model_name}")
            else:
                self._metrics.clear()
                logger.info("Reset all model stats")
