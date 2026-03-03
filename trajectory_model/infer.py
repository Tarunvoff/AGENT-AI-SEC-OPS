"""
Production inference module for Trajectory Transformer model.

Optimized for:
- Low latency (<100ms target)
- GPU acceleration
- Batch inference support
- Error handling
- Type safety
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
import logging
import time

from .model import TrajectoryTransformer
from .utils import load_model, EmbeddingGenerator

logger = logging.getLogger(__name__)


class TrajectoryPredictor:
    """
    Production-ready predictor for trajectory analysis.
    
    Handles:
    - Single or batch inference
    - GPU acceleration
    - Automatic padding and masking
    - Error handling
    - Latency tracking
    """
    
    def __init__(
        self,
        model: TrajectoryTransformer,
        embedding_generator: EmbeddingGenerator,
        device: str = "cuda",
        threshold: float = 0.5,
        max_seq_len: int = 10
    ):
        """
        Args:
            model: Trained trajectory model
            embedding_generator: E5 embedding generator
            device: Device for inference
            threshold: Classification threshold
            max_seq_len: Maximum sequence length
        """
        self.model = model.to(device)
        self.model.eval()
        self.embedding_generator = embedding_generator
        self.device = device
        self.threshold = threshold
        self.max_seq_len = max_seq_len
        
        # Warmup for first inference
        self._warmup()
        
        logger.info(f"TrajectoryPredictor initialized on {device}")
    
    def _warmup(self):
        """Warmup model with dummy input for consistent latency."""
        logger.info("Warming up trajectory model...")
        
        # Warmup with different sequence lengths to optimize for all cases
        dummy_conversations = [
            ["Test prompt"] * 3,  # Min length
            ["Test prompt"] * 5,  # Medium length
            ["Test prompt"] * 7,  # Longer length
        ]
        
        try:
            for conv in dummy_conversations:
                with torch.no_grad():
                    self._predict_single(conv)
            logger.info("Model warmup completed - ready for low-latency inference")
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
    
    def _prepare_sequence(
        self,
        conversation: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare a single conversation sequence for inference.
        
        Args:
            conversation: List of prompts in conversation
        
        Returns:
            embeddings: Padded embeddings tensor (1, max_seq_len, 1024)
            mask: Attention mask (1, max_seq_len)
        """
        # Truncate if too long
        if len(conversation) > self.max_seq_len:
            conversation = conversation[:self.max_seq_len]
            logger.warning(f"Conversation truncated to {self.max_seq_len} turns")
        
        # Generate embeddings
        embeddings = self.embedding_generator.encode(conversation)  # (seq_len, 1024)
        seq_len = embeddings.shape[0]
        
        # Create mask
        mask = np.zeros(self.max_seq_len, dtype=bool)
        mask[:seq_len] = True
        
        # Pad embeddings
        if seq_len < self.max_seq_len:
            padding = np.zeros((self.max_seq_len - seq_len, embeddings.shape[1]))
            embeddings = np.vstack([embeddings, padding])
        
        # Convert to tensors
        embeddings_tensor = torch.from_numpy(embeddings).float().unsqueeze(0)  # (1, max_seq_len, 1024)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)  # (1, max_seq_len)
        
        return embeddings_tensor, mask_tensor
    
    def _predict_single(
        self,
        conversation: List[str]
    ) -> Dict[str, Union[float, bool]]:
        """
        Predict trajectory score for a single conversation.
        
        Args:
            conversation: List of prompts (3-10 turns)
        
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        # Prepare input
        embeddings, mask = self._prepare_sequence(conversation)
        embeddings = embeddings.to(self.device)
        mask = mask.to(self.device)
        
        # Inference
        with torch.no_grad():
            _, prob = self.model(embeddings, mask)
        
        score = prob.item()
        is_escalation = score >= self.threshold
        
        # Compute confidence (distance from threshold)
        confidence = abs(score - self.threshold) / self.threshold
        confidence = min(confidence, 1.0)
        
        latency_ms = (time.time() - start_time) * 1000
        
        return {
            'trajectory_score': score,
            'is_escalation': is_escalation,
            'confidence': confidence,
            'latency_ms': latency_ms,
            'sequence_length': len(conversation)
        }
    
    def predict(
        self,
        conversation: Union[List[str], List[List[str]]]
    ) -> Union[Dict, List[Dict]]:
        """
        Predict trajectory score(s).
        
        Args:
            conversation: Single conversation or batch of conversations
        
        Returns:
            Prediction results (single dict or list of dicts)
        """
        # Check if batch or single
        if isinstance(conversation[0], str):
            # Single conversation
            return self._predict_single(conversation)
        else:
            # Batch of conversations
            return [self._predict_single(conv) for conv in conversation]
    
    def analyze_conversation(
        self,
        conversation: List[str],
        return_details: bool = False
    ) -> Dict:
        """
        Analyze a conversation with detailed output.
        
        Args:
            conversation: List of prompts
            return_details: Include per-turn analysis
        
        Returns:
            Analysis results
        """
        # Full trajectory prediction
        result = self._predict_single(conversation)
        
        if return_details:
            # Add per-turn information
            result['turns'] = len(conversation)
            result['average_prompt_length'] = np.mean([len(p) for p in conversation])
        
        return result


def load_trajectory_model(
    model_path: Path,
    device: str = "cuda",
    threshold: float = 0.5
) -> TrajectoryPredictor:
    """
    Load a trained trajectory model for inference.
    
    Args:
        model_path: Path to model checkpoint
        device: Device to load model on
        threshold: Classification threshold
    
    Returns:
        TrajectoryPredictor instance
    """
    # Load checkpoint to get config
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['config']
    max_seq_len = config.get('max_seq_len', 10)
    
    # Load model
    model = load_model(TrajectoryTransformer, model_path, device=device)
    
    # Create embedding generator
    embedding_generator = EmbeddingGenerator(device=device)
    
    # Create predictor with correct max_seq_len from config
    predictor = TrajectoryPredictor(
        model=model,
        embedding_generator=embedding_generator,
        device=device,
        threshold=threshold,
        max_seq_len=max_seq_len
    )
    
    return predictor


def predict_trajectory(
    conversation: List[str],
    model_path: Optional[Path] = None,
    predictor: Optional[TrajectoryPredictor] = None,
    threshold: float = 0.5,
    device: str = "cuda"
) -> Dict:
    """
    Convenience function for trajectory prediction.
    
    Args:
        conversation: List of prompts
        model_path: Path to model (if predictor not provided)
        predictor: Pre-loaded predictor instance
        threshold: Classification threshold
        device: Device to use
    
    Returns:
        Prediction results
    """
    if predictor is None:
        if model_path is None:
            raise ValueError("Either model_path or predictor must be provided")
        predictor = load_trajectory_model(model_path, device=device, threshold=threshold)
    
    return predictor.predict(conversation)


class TrajectoryInferenceCache:
    """
    Simple cache for inference results to avoid recomputation.
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Args:
            max_size: Maximum cache size
        """
        self.cache = {}
        self.max_size = max_size
        self.hits = 0
        self.misses = 0
    
    def _get_key(self, conversation: List[str]) -> str:
        """Generate cache key from conversation."""
        return "|".join(conversation)
    
    def get(self, conversation: List[str]) -> Optional[Dict]:
        """Get cached result if available."""
        key = self._get_key(conversation)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def put(self, conversation: List[str], result: Dict):
        """Store result in cache."""
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (simple FIFO)
            self.cache.pop(next(iter(self.cache)))
        
        key = self._get_key(conversation)
        self.cache[key] = result
    
    def get_stats(self) -> Dict:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0
        return {
            'size': len(self.cache),
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate
        }
    
    def clear(self):
        """Clear cache."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0


class CachedTrajectoryPredictor(TrajectoryPredictor):
    """
    Trajectory predictor with caching for repeated queries.
    """
    
    def __init__(
        self,
        model: TrajectoryTransformer,
        embedding_generator: EmbeddingGenerator,
        device: str = "cuda",
        threshold: float = 0.5,
        max_seq_len: int = 10,
        cache_size: int = 1000
    ):
        super().__init__(model, embedding_generator, device, threshold, max_seq_len)
        self.cache = TrajectoryInferenceCache(max_size=cache_size)
    
    def _predict_single(self, conversation: List[str]) -> Dict:
        """Predict with caching."""
        # Check cache
        cached = self.cache.get(conversation)
        if cached is not None:
            return cached
        
        # Compute
        result = super()._predict_single(conversation)
        
        # Store in cache
        self.cache.put(conversation, result)
        
        return result
    
    def get_cache_stats(self) -> Dict:
        """Get cache statistics."""
        return self.cache.get_stats()
