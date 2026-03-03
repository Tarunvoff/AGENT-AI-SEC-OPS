"""
Transformer-based Trajectory Model for Intent Escalation Detection.

Architecture:
- Linear projection: 1024 → 512
- Positional encoding
- TransformerEncoder (3 layers, 8 heads)
- Mask-aware mean pooling
- Linear 512 → 1
- Sigmoid output
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer inputs.
    
    Adds position information to embeddings using sinusoidal functions.
    """
    
    def __init__(self, d_model: int, max_len: int = 10, dropout: float = 0.1):
        """
        Args:
            d_model: Embedding dimension
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but part of state)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
        
        Returns:
            x with positional encoding added
        """
        # x shape: (batch_size, seq_len, d_model)
        x = x + self.pe[:x.size(1), :]
        return self.dropout(x)


class TrajectoryTransformer(nn.Module):
    """
    Transformer-based model for detecting malicious intent escalation
    across multi-turn prompt sequences.
    
    This model:
    1. Projects E5 embeddings (1024d) to internal dimension (512d)
    2. Adds positional encoding
    3. Processes sequence with Transformer encoder
    4. Performs masked mean pooling
    5. Outputs trajectory risk score
    """
    
    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.2,
        max_seq_len: int = 10
    ):
        """
        Args:
            input_dim: Input embedding dimension (E5 embeddings)
            hidden_dim: Internal transformer dimension
            num_layers: Number of transformer encoder layers
            num_heads: Number of attention heads
            dropout: Dropout probability
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.max_seq_len = max_seq_len
        
        # Linear projection: 1024 → 512
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            d_model=hidden_dim,
            max_len=max_seq_len,
            dropout=dropout
        )
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=False
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim)
        )
        
        # Output head
        self.output_layer = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._init_weights()
        
        logger.info(
            f"Initialized TrajectoryTransformer: "
            f"input_dim={input_dim}, hidden_dim={hidden_dim}, "
            f"layers={num_layers}, heads={num_heads}"
        )
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the trajectory model.
        
        Args:
            embeddings: Input embeddings (batch_size, seq_len, input_dim)
            mask: Attention mask (batch_size, seq_len) - True for valid positions
        
        Returns:
            logits: Raw output logits (batch_size,)
            probs: Sigmoid probabilities (batch_size,)
        """
        batch_size, seq_len, _ = embeddings.shape
        
        # Project to hidden dimension
        x = self.input_projection(embeddings)  # (batch_size, seq_len, hidden_dim)
        
        # Add positional encoding
        x = self.pos_encoder(x)  # (batch_size, seq_len, hidden_dim)
        
        # Create padding mask for transformer (True = ignore, False = attend)
        # Our mask is True for valid positions, so we need to invert
        src_key_padding_mask = ~mask  # (batch_size, seq_len)
        
        # Pass through transformer encoder
        encoded = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask
        )  # (batch_size, seq_len, hidden_dim)
        
        # Masked mean pooling (only average over valid positions)
        # Expand mask for broadcasting
        mask_expanded = mask.unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        
        # Sum over valid positions
        sum_embeddings = (encoded * mask_expanded).sum(dim=1)  # (batch_size, hidden_dim)
        
        # Divide by number of valid positions (to get mean)
        sum_mask = mask_expanded.sum(dim=1)  # (batch_size, 1)
        sum_mask = torch.clamp(sum_mask, min=1e-9)  # Avoid division by zero
        
        pooled = sum_embeddings / sum_mask  # (batch_size, hidden_dim)
        
        # Output layer
        logits = self.output_layer(pooled).squeeze(-1)  # (batch_size,)
        
        # Apply sigmoid for probability
        probs = torch.sigmoid(logits)
        
        return logits, probs
    
    def predict(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
        threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions with threshold.
        
        Args:
            embeddings: Input embeddings
            mask: Attention mask
            threshold: Classification threshold
        
        Returns:
            predictions: Binary predictions (0 or 1)
            probs: Probability scores
        """
        _, probs = self.forward(embeddings, mask)
        predictions = (probs >= threshold).long()
        return predictions, probs
    
    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_config(self) -> dict:
        """Get model configuration."""
        return {
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'num_heads': self.num_heads,
            'dropout': self.dropout,
            'max_seq_len': self.max_seq_len
        }


def create_trajectory_model(
    input_dim: int = 1024,
    hidden_dim: int = 512,
    num_layers: int = 3,
    num_heads: int = 8,
    dropout: float = 0.2,
    max_seq_len: int = 10,
    device: str = "cuda"
) -> TrajectoryTransformer:
    """
    Factory function to create and initialize trajectory model.
    
    Args:
        input_dim: Input embedding dimension
        hidden_dim: Internal transformer dimension
        num_layers: Number of transformer layers
        num_heads: Number of attention heads
        dropout: Dropout probability
        max_seq_len: Maximum sequence length
        device: Device to place model on
    
    Returns:
        Initialized TrajectoryTransformer model
    """
    model = TrajectoryTransformer(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        max_seq_len=max_seq_len
    )
    
    model = model.to(device)
    
    param_count = model.count_parameters()
    logger.info(f"Created model with {param_count:,} trainable parameters")
    
    return model
