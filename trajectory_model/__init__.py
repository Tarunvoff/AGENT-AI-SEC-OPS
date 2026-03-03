"""
Trajectory Model Module - Phase 3: Transformer-Based Intent Trajectory Modeling

Production inference interface only.
Training components (dataset.py, train.py, evaluate.py) are in experiments/training/trajectory/.
"""

from .model import TrajectoryTransformer
from .infer import predict_trajectory, load_trajectory_model

__all__ = [
    'TrajectoryTransformer',
    'predict_trajectory',
    'load_trajectory_model',
]

__version__ = "1.0.0"
