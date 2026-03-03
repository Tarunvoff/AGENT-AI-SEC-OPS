"""
Learned Fusion Engine Model
Production-grade PyTorch model for fusing multiple threat detection signals.
"""

import torch
import torch.nn as nn
from typing import Tuple


class FusionMLP(nn.Module):
    """
    Multi-layer perceptron for fusing threat detection signals.
    
    Input features (6):
        - anomaly_score
        - if_score
        - pattern_score
        - max_similarity_score
        - trajectory_score
        - intent_entropy
    
    Output:
        - Raw logit (single value, no sigmoid)
    """
    
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),

            nn.Linear(32, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 6)
        
        Returns:
            Logits of shape (batch_size, 1)
        """
        return self.net(x)
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.
        
        Args:
            x: Input tensor of shape (batch_size, 6)
        
        Returns:
            Probabilities of shape (batch_size, 1)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.sigmoid(logits)
        return probs
