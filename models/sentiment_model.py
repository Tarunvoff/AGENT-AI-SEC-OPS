"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
models/sentiment_model.py

Sentiment classification using:
  cardiffnlp/twitter-roberta-base-sentiment

Labels (mapped from model outputs):
  LABEL_0 → "negative"
  LABEL_1 → "neutral"
  LABEL_2 → "positive"

The model is loaded once per process and reused (singleton pattern).
Designed to handle both single texts and batches efficiently.
=============================================================================
"""

from __future__ import annotations

import logging
import sys
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from backend.config import DEVICE, MAX_SEQ_LENGTH, SENTIMENT_LABELS, SENTIMENT_MODEL_ID

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical label mapping from model output indices → human-readable strings
# ---------------------------------------------------------------------------
_LABEL_MAP: dict[str, str] = {
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
}


class SentimentModel:
    """
    Thin wrapper around cardiffnlp/twitter-roberta-base-sentiment.

    Methods
    -------
    classify(text) -> str
        Returns the predicted sentiment label for a single text.

    classify_batch(texts) -> List[str]
        Returns a list of predicted sentiment labels.

    classify_with_scores(text) -> Dict[str, float]
        Returns a dict mapping each label to its probability score.
    """

    def __init__(self, device: str = DEVICE) -> None:
        import pathlib
        self.device = device
        self.model_id = SENTIMENT_MODEL_ID

        # Prefer a local safetensors copy (avoids CVE-2025-32434 check in
        # transformers 5.x when torch < 2.6 and only .bin is cached).
        _local = pathlib.Path(__file__).parent / "sentiment_local"
        _source = str(_local) if (_local / "model.safetensors").exists() else self.model_id

        logger.info("Loading sentiment tokeniser from %s …", _source)
        self.tokenizer = AutoTokenizer.from_pretrained(_source)

        logger.info("Loading sentiment model from %s (device=%s) …",
                    _source, self.device)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            _source
        ).to(self.device)
        self.model.eval()

        # Build id2label from model config (preserving original casing)
        self.id2label: dict[int, str] = {
            idx: _LABEL_MAP.get(lbl, lbl.lower())
            for idx, lbl in self.model.config.id2label.items()
        }

        logger.info(
            "Sentiment model loaded. Labels: %s",
            list(self.id2label.values()),
        )

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _infer(self, texts: List[str]) -> torch.Tensor:
        """
        Run a forward pass and return softmax probabilities.

        Returns:
            Tensor of shape (batch, num_labels)
        """
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        logits = self.model(**encoded).logits                     # (batch, labels)
        probs  = F.softmax(logits, dim=-1)                        # normalise
        return probs.cpu().float()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def classify(self, text: str) -> str:
        """
        Classify a single text string.

        Returns:
            One of "negative", "neutral", "positive".
        """
        probs = self._infer([text])                               # (1, labels)
        predicted_id = int(probs.argmax(dim=-1)[0].item())
        return self.id2label[predicted_id]

    def classify_batch(self, texts: List[str], batch_size: int = 64) -> List[str]:
        """
        Classify a list of text strings.

        Returns:
            List of labels in the same order.
        """
        results: list[str] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            probs = self._infer(chunk)
            predicted_ids = probs.argmax(dim=-1).tolist()
            results.extend(self.id2label[pid] for pid in predicted_ids)
        return results

    def classify_with_scores(self, text: str) -> Dict[str, float]:
        """
        Return probability scores for all three classes.

        Returns:
            Dict like {"negative": 0.12, "neutral": 0.05, "positive": 0.83}
        """
        probs = self._infer([text])[0]                            # (labels,)
        return {
            self.id2label[idx]: float(prob)
            for idx, prob in enumerate(probs.tolist())
        }


# =============================================================================
# Singleton factory
# =============================================================================

_sentiment_model: SentimentModel | None = None


def get_sentiment_model() -> SentimentModel:
    """Return (or lazily create) the module-level SentimentModel singleton."""
    global _sentiment_model
    if _sentiment_model is None:
        _sentiment_model = SentimentModel()
    return _sentiment_model
