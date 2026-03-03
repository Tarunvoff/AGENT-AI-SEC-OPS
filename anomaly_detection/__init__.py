"""
=============================================================================
SENTINEL-AI — Phase 2: Semantic Anomaly Detection Engine
anomaly_detection/__init__.py

Public re-exports for the anomaly_detection package.
=============================================================================
"""

from anomaly_detection.model import AnomalyDetector
from anomaly_detection.detect import (
    load_model,
    predict_anomaly,
    predict_anomaly_from_text,
)

__all__ = [
    "AnomalyDetector",
    "load_model",
    "predict_anomaly",
    "predict_anomaly_from_text",
]
