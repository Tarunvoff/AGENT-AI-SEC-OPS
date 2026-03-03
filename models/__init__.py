"""Model artifact path constants.

Usage:
    from models import FUSION_MODEL_PATH, TRAJECTORY_MODEL_PATH
"""
from pathlib import Path

MODELS_DIR = Path(__file__).parent

FUSION_MODEL_PATH = MODELS_DIR / "fusion_model.pt"
FUSION_THRESHOLD_PATH = MODELS_DIR / "fusion_threshold.json"
ISOLATION_FOREST_PATH = MODELS_DIR / "isolation_forest.pkl"
TRAJECTORY_MODEL_PATH = MODELS_DIR / "trajectory_model_best.pt"
TRAJECTORY_CONFIG_PATH = MODELS_DIR / "trajectory_model_best_config.json"
FEATURE_STATS_PATH = MODELS_DIR / "training_feature_stats.json"

__all__ = [
    "MODELS_DIR",
    "FUSION_MODEL_PATH",
    "FUSION_THRESHOLD_PATH",
    "ISOLATION_FOREST_PATH",
    "TRAJECTORY_MODEL_PATH",
    "TRAJECTORY_CONFIG_PATH",
    "FEATURE_STATS_PATH",
]
