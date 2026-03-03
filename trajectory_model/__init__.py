"""
Trajectory Model Module - Phase 3: Transformer-Based Intent Trajectory Modeling

This module implements a Transformer-based architecture for detecting multi-step
malicious intent escalation across prompt sequences.

Components:
- dataset.py: Dataset handling with padding and attention masks
- model.py: Transformer encoder architecture
- train.py: Training pipeline with GPU optimization
- evaluate.py: Evaluation metrics and reporting
- infer.py: Production inference interface
- utils.py: Embedding generation and utilities
"""

from .model import TrajectoryTransformer
from .infer import predict_trajectory, load_trajectory_model
from .dataset import TrajectoryDataset

__all__ = [
    'TrajectoryTransformer',
    'predict_trajectory',
    'load_trajectory_model',
    'TrajectoryDataset'
]

__version__ = "1.0.0"
