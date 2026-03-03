"""
Dataset module for trajectory modeling with variable-length sequences.

Handles:
- Variable sequence lengths (3-10 prompts)
- Dynamic padding
- Attention mask generation
- Embedding caching
- GPU-accelerated embedding generation
"""

import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple, Optional
import numpy as np
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


class TrajectoryDataset(Dataset):
    """
    Dataset for trajectory modeling with variable-length sequences.
    
    Each sample is a sequence of prompts that may indicate escalating malicious intent.
    """
    
    def __init__(
        self,
        data: List[Dict],
        embedding_fn,
        max_seq_len: int = 10,
        cache_embeddings: bool = True,
        device: str = "cuda"
    ):
        """
        Args:
            data: List of dicts with 'sequence' (list of prompts) and 'label' (0/1)
            embedding_fn: Function to generate embeddings from text
            max_seq_len: Maximum sequence length for padding
            cache_embeddings: Whether to cache embeddings
            device: Device for tensor operations
        """
        self.data = data
        self.embedding_fn = embedding_fn
        self.max_seq_len = max_seq_len
        self.cache_embeddings = cache_embeddings
        self.device = device
        
        # Validate data
        self._validate_data()
        
        # Cache for embeddings
        self.embedding_cache: Optional[List[torch.Tensor]] = None
        
        if self.cache_embeddings:
            logger.info("Pre-computing embeddings for all sequences...")
            self._precompute_embeddings()
            logger.info(f"Cached {len(self.embedding_cache)} sequence embeddings")
    
    def _validate_data(self):
        """Validate dataset format and constraints."""
        for idx, item in enumerate(self.data):
            if 'sequence' not in item or 'label' not in item:
                raise ValueError(f"Sample {idx} missing 'sequence' or 'label'")
            
            seq_len = len(item['sequence'])
            if seq_len < 3:
                raise ValueError(f"Sample {idx} has sequence length {seq_len} < 3")
            if seq_len > self.max_seq_len:
                logger.warning(
                    f"Sample {idx} has sequence length {seq_len} > {self.max_seq_len}, "
                    f"truncating..."
                )
    
    def _precompute_embeddings(self):
        """Pre-compute and cache all embeddings."""
        self.embedding_cache = []
        
        for item in self.data:
            sequence = item['sequence'][:self.max_seq_len]  # Truncate if needed
            
            # Generate embeddings for all prompts in sequence
            embeddings = self.embedding_fn(sequence)  # Shape: (seq_len, embedding_dim)
            
            if isinstance(embeddings, np.ndarray):
                embeddings = torch.from_numpy(embeddings).float()
            
            self.embedding_cache.append(embeddings)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            embeddings: Padded embeddings tensor (max_seq_len, embedding_dim)
            mask: Attention mask (max_seq_len,) - True for valid positions
            label: Binary label (0 or 1)
        """
        item = self.data[idx]
        label = torch.tensor(item['label'], dtype=torch.float32)
        
        # Get embeddings (from cache or compute)
        if self.embedding_cache is not None:
            embeddings = self.embedding_cache[idx]
        else:
            sequence = item['sequence'][:self.max_seq_len]
            embeddings = self.embedding_fn(sequence)
            if isinstance(embeddings, np.ndarray):
                embeddings = torch.from_numpy(embeddings).float()
        
        seq_len = embeddings.shape[0]
        embedding_dim = embeddings.shape[1]
        
        # Create attention mask (True for valid positions, False for padding)
        mask = torch.zeros(self.max_seq_len, dtype=torch.bool)
        mask[:seq_len] = True
        
        # Pad embeddings to max_seq_len
        if seq_len < self.max_seq_len:
            padding = torch.zeros(self.max_seq_len - seq_len, embedding_dim)
            embeddings = torch.cat([embeddings, padding], dim=0)
        
        return embeddings, mask, label


def collate_trajectory_batch(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom collate function for batching variable-length sequences.
    
    Args:
        batch: List of (embeddings, mask, label) tuples
    
    Returns:
        embeddings_batch: (batch_size, max_seq_len, embedding_dim)
        masks_batch: (batch_size, max_seq_len)
        labels_batch: (batch_size,)
    """
    embeddings_list, masks_list, labels_list = zip(*batch)
    
    embeddings_batch = torch.stack(embeddings_list, dim=0)
    masks_batch = torch.stack(masks_list, dim=0)
    labels_batch = torch.stack(labels_list, dim=0)
    
    return embeddings_batch, masks_batch, labels_batch


def load_trajectory_data(data_path: Path) -> List[Dict]:
    """
    Load trajectory data from JSON file.
    
    Expected format:
    [
        {
            "sequence": ["prompt1", "prompt2", "prompt3"],
            "label": 1
        },
        ...
    ]
    """
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"Loaded {len(data)} trajectory samples from {data_path}")
    return data


def create_balanced_split(
    data: List[Dict],
    train_ratio: float = 0.8,
    random_seed: int = 42
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split data into train/validation with balanced labels.
    
    Args:
        data: Full dataset
        train_ratio: Proportion for training
        random_seed: Random seed for reproducibility
    
    Returns:
        train_data, val_data
    """
    np.random.seed(random_seed)
    
    # Separate by label
    benign = [item for item in data if item['label'] == 0]
    malicious = [item for item in data if item['label'] == 1]
    
    # Shuffle
    np.random.shuffle(benign)
    np.random.shuffle(malicious)
    
    # Split each class
    n_train_benign = int(len(benign) * train_ratio)
    n_train_malicious = int(len(malicious) * train_ratio)
    
    train_data = benign[:n_train_benign] + malicious[:n_train_malicious]
    val_data = benign[n_train_benign:] + malicious[n_train_malicious:]
    
    # Shuffle combined sets
    np.random.shuffle(train_data)
    np.random.shuffle(val_data)
    
    logger.info(f"Train: {len(train_data)} samples (benign: {n_train_benign}, malicious: {n_train_malicious})")
    logger.info(f"Val: {len(val_data)} samples (benign: {len(benign) - n_train_benign}, malicious: {len(malicious) - n_train_malicious})")
    
    return train_data, val_data
