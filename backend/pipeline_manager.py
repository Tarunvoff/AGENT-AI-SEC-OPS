"""
Pipeline Manager - Manages the threat representation pipeline
Orchestrates embedding, intent, sentiment models and threat extraction.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.embedding_models import E5EmbeddingModel, BGEEmbeddingModel
from models.intent_model import IntentModel
from models.sentiment_model import SentimentModel
from fusion_engine.model import FusionMLP
from threat_representation.pipeline import ThreatRepresentationPipeline
from threat_representation.threat_object import ThreatObject
from backend.model_registry import ModelRegistry, ModelType

logger = logging.getLogger(__name__)


class PipelineManager:
    """
    Manages the complete threat representation pipeline.
    
    Features:
    - Initialize all models (embeddings, intent, sentiment)
    - Process prompts through full pipeline
    - Track pipeline performance
    - Support hot-reload of individual models
    - Health monitoring
    """
    
    def __init__(
        self,
        device: Optional[str] = None,
        model_registry: Optional[ModelRegistry] = None
    ):
        """
        Initialize pipeline manager.
        
        Args:
            device: Torch device (cuda/cpu)
            model_registry: Model registry for tracking
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.registry = model_registry or ModelRegistry()
        
        logger.info(f"=== Initializing Pipeline Manager (device={self.device}) ===")
        
        # Initialize models
        self._init_models()
        
        # Initialize threat pipeline
        self.threat_pipeline = ThreatRepresentationPipeline()
        
        # Performance tracking
        self.pipeline_runs = 0
        self.total_pipeline_time = 0.0
        self.last_run_at: Optional[datetime] = None
        
        logger.info("✓ Pipeline Manager initialized")
    
    def _init_models(self) -> None:
        """Initialize all models for the pipeline."""
        
        # 1. E5 Embedding Model
        try:
            logger.info("Loading E5 embedding model...")
            self.e5_model = E5EmbeddingModel(device=self.device)
            self.registry.register(
                ModelType.EMBEDDING_E5,
                self.e5_model,
                model_path="intfloat/e5-base-v2",
                device=self.device
            )
        except Exception as e:
            logger.error(f"Failed to load E5 model: {e}")
            self.e5_model = None
        
        # 2. BGE Embedding Model
        try:
            logger.info("Loading BGE embedding model...")
            self.bge_model = BGEEmbeddingModel(device=self.device)
            self.registry.register(
                ModelType.EMBEDDING_BGE,
                self.bge_model,
                model_path="BAAI/bge-base-en-v1.5",
                device=self.device
            )
        except Exception as e:
            logger.error(f"Failed to load BGE model: {e}")
            self.bge_model = None
        
        # 3. Intent Model
        try:
            logger.info("Loading Intent classification model...")
            self.intent_model = IntentModel(device=self.device)
            self.registry.register(
                ModelType.INTENT,
                self.intent_model,
                model_path="facebook/bart-large-mnli",
                device=self.device
            )
        except Exception as e:
            logger.error(f"Failed to load Intent model: {e}")
            self.intent_model = None
        
        # 4. Sentiment Model
        try:
            logger.info("Loading Sentiment analysis model...")
            self.sentiment_model = SentimentModel(device=self.device)
            self.registry.register(
                ModelType.SENTIMENT,
                self.sentiment_model,
                model_path="cardiffnlp/twitter-roberta-base-sentiment",
                device=self.device
            )
        except Exception as e:
            logger.error(f"Failed to load Sentiment model: {e}")
            self.sentiment_model = None

        # 5. Fusion Model
        try:
            logger.info("Loading Fusion model...")
            self.fusion_model = FusionMLP()
            fusion_path = Path(__file__).parent.parent / "models" / "fusion_model.pt"
            if fusion_path.exists():
                state = torch.load(str(fusion_path), map_location=self.device, weights_only=True)
                # state may be a full checkpoint dict or just the state_dict
                if isinstance(state, dict) and "model_state_dict" in state:
                    self.fusion_model.load_state_dict(state["model_state_dict"])
                elif isinstance(state, dict) and any(k in state for k in ("net.0.weight", "0.weight")):
                    self.fusion_model.load_state_dict(state)
                else:
                    self.fusion_model.load_state_dict(state)
            self.fusion_model.to(self.device)
            self.fusion_model.eval()
            self.registry.register(
                ModelType.FUSION,
                self.fusion_model,
                model_path=str(fusion_path),
                device=self.device
            )
        except Exception as e:
            logger.error(f"Failed to load Fusion model: {e}")
            self.fusion_model = None
    
    def process_prompt(self, prompt: str) -> ThreatObject:
        """
        Process a prompt through the full threat representation pipeline.
        
        Args:
            prompt: Input text to analyze
            
        Returns:
            ThreatObject with complete analysis
        """
        start_time = time.time()
        
        try:
            # Get embeddings
            e5_embedding = None
            bge_embedding = None
            
            if self.e5_model:
                emb_start = time.time()
                e5_embedding = self.e5_model.encode(prompt)
                self.registry.record_inference(
                    ModelType.EMBEDDING_E5,
                    time.time() - emb_start,
                    success=True
                )
            
            if self.bge_model:
                emb_start = time.time()
                bge_embedding = self.bge_model.encode(prompt)
                self.registry.record_inference(
                    ModelType.EMBEDDING_BGE,
                    time.time() - emb_start,
                    success=True
                )
            
            # Get intent
            intent = None
            intent_scores = None
            if self.intent_model:
                intent_start = time.time()
                intent = self.intent_model.classify(prompt)
                intent_scores = self.intent_model.classify_with_scores(prompt)
                self.registry.record_inference(
                    ModelType.INTENT,
                    time.time() - intent_start,
                    success=True
                )
            
            # Get sentiment
            sentiment = None
            sentiment_scores = None
            if self.sentiment_model:
                sent_start = time.time()
                sentiment = self.sentiment_model.classify(prompt)
                sentiment_scores = self.sentiment_model.classify_with_scores(prompt)
                self.registry.record_inference(
                    ModelType.SENTIMENT,
                    time.time() - sent_start,
                    success=True
                )
            
            # Use threat pipeline for entity extraction and tokenization
            threat_obj = self.threat_pipeline.process(prompt)
            
            # Enhance threat object with our embeddings and classifications
            if e5_embedding is not None:
                threat_obj.e5_embedding = e5_embedding
            if bge_embedding is not None:
                threat_obj.bge_embedding = bge_embedding
            if intent:
                threat_obj.intent = intent
                threat_obj.intent_scores = intent_scores
            if sentiment:
                threat_obj.sentiment = sentiment
                threat_obj.sentiment_scores = sentiment_scores
            
            # Track performance
            duration = time.time() - start_time
            self.pipeline_runs += 1
            self.total_pipeline_time += duration
            self.last_run_at = datetime.now()
            
            return threat_obj
            
        except Exception as e:
            logger.error(f"Pipeline processing error: {e}")
            raise
    
    def process_batch(self, prompts: List[str]) -> List[ThreatObject]:
        """
        Process multiple prompts through the pipeline.
        
        Args:
            prompts: List of input texts
            
        Returns:
            List of ThreatObjects
        """
        results = []
        for prompt in prompts:
            try:
                threat_obj = self.process_prompt(prompt)
                results.append(threat_obj)
            except Exception as e:
                logger.error(f"Error processing prompt in batch: {e}")
                # Create minimal threat object on error
                results.append(ThreatObject(text=prompt))
        
        return results
    
    def get_model_status(self) -> Dict[str, Any]:
        """Get status of all models in the pipeline."""
        return {
            "e5_embedding": self._check_model_status(ModelType.EMBEDDING_E5),
            "bge_embedding": self._check_model_status(ModelType.EMBEDDING_BGE),
            "intent": self._check_model_status(ModelType.INTENT),
            "sentiment": self._check_model_status(ModelType.SENTIMENT),
            "fusion": self._check_model_status(ModelType.FUSION)
        }
    
    def _check_model_status(self, model_type: ModelType) -> Dict[str, Any]:
        """Check status of a specific model."""
        model_info = self.registry.get_model_info(model_type)
        if model_info:
            return {
                "loaded": True,
                "status": model_info.status.value,
                "device": model_info.device,
                "inference_count": model_info.inference_count,
                "avg_time_ms": model_info.get_avg_inference_time() * 1000,
                "error_count": model_info.error_count
            }
        else:
            return {
                "loaded": False,
                "status": "not_loaded"
            }
    
    def get_pipeline_statistics(self) -> Dict[str, Any]:
        """Get pipeline performance statistics."""
        avg_time = (
            self.total_pipeline_time / self.pipeline_runs
            if self.pipeline_runs > 0 else 0.0
        )
        
        return {
            "total_runs": self.pipeline_runs,
            "total_time_sec": self.total_pipeline_time,
            "avg_time_sec": avg_time,
            "avg_time_ms": avg_time * 1000,
            "last_run_at": self.last_run_at.isoformat() if self.last_run_at else None,
            "models": self.get_model_status()
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check on the pipeline."""
        model_health = self.registry.health_check()
        
        # Check each model
        issues = []
        
        if not self.registry.is_loaded(ModelType.EMBEDDING_E5):
            issues.append("E5 embedding model not loaded")
        if not self.registry.is_loaded(ModelType.EMBEDDING_BGE):
            issues.append("BGE embedding model not loaded")
        if not self.registry.is_loaded(ModelType.INTENT):
            issues.append("Intent model not loaded")
        if not self.registry.is_loaded(ModelType.SENTIMENT):
            issues.append("Sentiment model not loaded")
        if not self.registry.is_loaded(ModelType.FUSION):
            issues.append("Fusion model not loaded")
        
        overall_status = "healthy" if len(issues) == 0 else "degraded"
        
        return {
            "status": overall_status,
            "issues": issues,
            "model_health": model_health,
            "pipeline_stats": self.get_pipeline_statistics()
        }
    
    def reload_model(self, model_name: str) -> bool:
        """
        Hot-reload a specific model.
        
        Args:
            model_name: Name of model to reload (e5, bge, intent, sentiment)
            
        Returns:
            True if reload successful
        """
        def _load_fusion():
            m = FusionMLP()
            fusion_path = Path(__file__).parent.parent / "models" / "fusion_model.pt"
            if fusion_path.exists():
                state = torch.load(str(fusion_path), map_location=self.device, weights_only=True)
                if isinstance(state, dict) and "model_state_dict" in state:
                    m.load_state_dict(state["model_state_dict"])
                else:
                    m.load_state_dict(state)
            m.to(self.device)
            m.eval()
            return m

        model_map = {
            "e5": (ModelType.EMBEDDING_E5, lambda: E5EmbeddingModel(device=self.device)),
            "bge": (ModelType.EMBEDDING_BGE, lambda: BGEEmbeddingModel(device=self.device)),
            "intent": (ModelType.INTENT, lambda: IntentModel(device=self.device)),
            "sentiment": (ModelType.SENTIMENT, lambda: SentimentModel(device=self.device)),
            "fusion": (ModelType.FUSION, _load_fusion)
        }
        
        if model_name not in model_map:
            logger.error(f"Unknown model: {model_name}")
            return False
        
        model_type, loader = model_map[model_name]
        success = self.registry.reload_model(model_type, loader)
        
        if success:
            # Update local reference
            new_instance = self.registry.get_model(model_type)
            if model_name == "e5":
                self.e5_model = new_instance
            elif model_name == "bge":
                self.bge_model = new_instance
            elif model_name == "intent":
                self.intent_model = new_instance
            elif model_name == "sentiment":
                self.sentiment_model = new_instance
            elif model_name == "fusion":
                self.fusion_model = new_instance
        
        return success
    
    def get_model_configs(self) -> Dict[str, Any]:
        """Get configuration for all models."""
        configs = {}
        
        if self.e5_model:
            configs["e5"] = {
                "model_id": getattr(self.e5_model, 'model_id', 'intfloat/e5-base-v2'),
                "device": self.device,
                "embedding_dim": 768
            }
        
        if self.bge_model:
            configs["bge"] = {
                "model_id": getattr(self.bge_model, 'model_id', 'BAAI/bge-base-en-v1.5'),
                "device": self.device,
                "embedding_dim": 768
            }
        
        if self.intent_model:
            configs["intent"] = {
                "model_id": getattr(self.intent_model, 'model_id', 'facebook/bart-large-mnli'),
                "device": self.device,
                "candidate_labels": getattr(self.intent_model, 'default_labels', [])
            }
        
        if self.sentiment_model:
            configs["sentiment"] = {
                "model_id": getattr(self.sentiment_model, 'model_id', 'cardiffnlp/twitter-roberta-base-sentiment'),
                "device": self.device,
                "labels": ["negative", "neutral", "positive"]
            }
        
        return configs
