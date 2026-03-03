"""
Utility functions for trajectory modeling.

Handles:
- Embedding generation using E5 model
- Model save/load
- Configuration management
- Logging setup
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Union
from pathlib import Path
import json
import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    GPU-accelerated embedding generator using intfloat/e5-large-v2.
    
    This wraps the existing E5 model for trajectory-specific use.
    """
    
    def __init__(
        self,
        model_name: str = "intfloat/e5-large-v2",
        device: str = "cuda",
        batch_size: int = 32
    ):
        """
        Args:
            model_name: Hugging Face model name
            device: Device for computation
            batch_size: Batch size for embedding generation
        """
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        
        logger.info(f"Loading embedding model: {model_name}")
        try:
            # Try loading from local cache first
            self.model = SentenceTransformer(model_name, device=self.device, local_files_only=True)
        except Exception as e:
            logger.warning(f"Failed to load from cache, downloading: {e}")
            # Fall back to downloading if not cached
            self.model = SentenceTransformer(model_name, device=self.device)
        self.model.eval()
        
        logger.info(f"Embedding model loaded on {self.device}")
    
    def encode(
        self,
        texts: Union[str, List[str]],
        prefix: str = "passage: ",
        normalize: bool = True,
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Generate embeddings for text(s).
        
        Args:
            texts: Single text or list of texts
            prefix: Prefix for E5 model (use "passage: " for documents)
            normalize: Whether to normalize embeddings
            show_progress: Show progress bar
        
        Returns:
            Embeddings array: (n_texts, embedding_dim)
        """
        # Handle single string
        if isinstance(texts, str):
            texts = [texts]
        
        # Add prefix for E5 model
        texts_with_prefix = [prefix + text for text in texts]
        
        # Generate embeddings
        with torch.no_grad():
            embeddings = self.model.encode(
                texts_with_prefix,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=normalize,
                convert_to_numpy=True
            )
        
        return embeddings
    
    def __call__(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Allow calling the generator directly."""
        return self.encode(texts)


def save_model(
    model: torch.nn.Module,
    save_path: Path,
    config: Optional[Dict] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict] = None
):
    """
    Save model checkpoint with configuration and training state.
    
    Args:
        model: PyTorch model
        save_path: Path to save model
        config: Model configuration
        optimizer: Optimizer state
        epoch: Current epoch
        metrics: Training metrics
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config or model.get_config(),
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    if epoch is not None:
        checkpoint['epoch'] = epoch
    
    if metrics is not None:
        checkpoint['metrics'] = metrics
    
    torch.save(checkpoint, save_path)
    logger.info(f"Model saved to {save_path}")
    
    # Save config separately as JSON for easy inspection
    if config or hasattr(model, 'get_config'):
        config_path = save_path.parent / f"{save_path.stem}_config.json"
        config_dict = config or model.get_config()
        with open(config_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        logger.info(f"Config saved to {config_path}")


def load_model(
    model_class,
    load_path: Path,
    device: str = "cuda"
) -> torch.nn.Module:
    """
    Load model from checkpoint.
    
    Args:
        model_class: Model class (e.g., TrajectoryTransformer)
        load_path: Path to checkpoint
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    load_path = Path(load_path)
    
    if not load_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {load_path}")
    
    logger.info(f"Loading model from {load_path}")
    
    checkpoint = torch.load(load_path, map_location=device)
    config = checkpoint['config']
    
    # Create model with saved configuration
    model = model_class(**config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    logger.info(f"Model loaded successfully")
    
    if 'epoch' in checkpoint:
        logger.info(f"Checkpoint from epoch {checkpoint['epoch']}")
    
    if 'metrics' in checkpoint:
        logger.info(f"Checkpoint metrics: {checkpoint['metrics']}")
    
    return model


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed}")


def get_device() -> str:
    """
    Get the best available device.
    
    Returns:
        Device string ('cuda' or 'cpu')
    """
    if torch.cuda.is_available():
        device = "cuda"
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = "cpu"
        logger.warning("CUDA not available, using CPU")
    
    return device


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[Path] = None
):
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    """
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.
    """
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        """
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for metrics to maximize, 'min' for metrics to minimize
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        self.comparison_op = np.greater if mode == 'max' else np.less
    
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation score
        
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.comparison_op(score, self.best_score + self.min_delta):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                logger.info(f"Early stopping triggered after {self.counter} epochs without improvement")
                return True
        
        return False


def format_time(seconds: float) -> str:
    """
    Format seconds into human-readable time string.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"
