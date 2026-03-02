"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
models/intent_model.py

Zero-shot intent classification using:
  facebook/bart-large-mnli

Candidate labels are defined in config.py.  The model computes a natural
language inference (NLI) score between the input text and each label
hypothesis, then returns the label with the highest score.

The wrapper exposes both single-text and batch-text interfaces and includes
full score breakdowns for downstream analytics.
=============================================================================
"""

from __future__ import annotations

import logging
import sys
from typing import Dict, List

import torch
from transformers import pipeline

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from backend.config import DEVICE, INTENT_CANDIDATE_LABELS, INTENT_MODEL_ID

logger = logging.getLogger(__name__)


class IntentModel:
    """
    Zero-shot intent classifier powered by facebook/bart-large-mnli.

    The HuggingFace zero-shot pipeline is used directly; it is thread-safe
    for inference-only workloads.

    Methods
    -------
    classify(text, labels=None) -> str
        Returns the top-scoring intent label for a single text.

    classify_with_scores(text, labels=None) -> Dict[str, float]
        Returns all candidate labels with their NLI entailment scores.

    classify_batch(texts, labels=None) -> List[str]
        Returns the top intent for each text in a list.
    """

    def __init__(self, device: str = DEVICE) -> None:
        self.device = device
        self.model_id = INTENT_MODEL_ID
        self.default_labels = INTENT_CANDIDATE_LABELS

        # Determine device index for pipeline:
        # -1 = CPU, 0 = GPU:0, etc.
        if device.startswith("cuda"):
            device_index = int(device.split(":")[-1]) if ":" in device else 0
        else:
            device_index = -1

        logger.info(
            "Loading zero-shot pipeline from %s (device=%s) …",
            self.model_id, self.device,
        )
        self._pipe = pipeline(
            "zero-shot-classification",
            model=self.model_id,
            device=device_index,
            dtype=torch.float32,
        )
        logger.info(
            "Intent model loaded. Default candidate labels (%d): %s",
            len(self.default_labels),
            self.default_labels,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def classify(
        self,
        text: str,
        labels: List[str] | None = None,
    ) -> str:
        """
        Return the single highest-scoring intent label.

        Args:
            text:   Input prompt text.
            labels: Override candidate labels (optional).

        Returns:
            String — top intent label.
        """
        candidate_labels = labels or self.default_labels
        result = self._pipe(text, candidate_labels=candidate_labels)
        return result["labels"][0]

    def classify_with_scores(
        self,
        text: str,
        labels: List[str] | None = None,
    ) -> Dict[str, float]:
        """
        Return all candidate labels with their entailment probability scores.

        Args:
            text:   Input prompt text.
            labels: Override candidate labels (optional).

        Returns:
            Dict mapping label → probability  (sorted descending by score).
        """
        candidate_labels = labels or self.default_labels
        result = self._pipe(text, candidate_labels=candidate_labels)
        return dict(zip(result["labels"], result["scores"]))

    def classify_batch(
        self,
        texts: List[str],
        labels: List[str] | None = None,
        batch_size: int = 8,
    ) -> List[str]:
        """
        Classify a list of texts, returning the top intent per text.

        Note: zero-shot classification is comparatively slow per sample.
        Batch size is kept conservatively small (8) by default.

        Returns:
            List of top-intent strings, same order as input.
        """
        candidate_labels = labels or self.default_labels
        results: list[str] = []

        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            batch_results = self._pipe(chunk, candidate_labels=candidate_labels)
            # _pipe returns a list when given a list
            if isinstance(batch_results, list):
                results.extend(r["labels"][0] for r in batch_results)
            else:
                results.append(batch_results["labels"][0])

        return results

    def classify_batch_with_scores(
        self,
        texts: List[str],
        labels: List[str] | None = None,
        batch_size: int = 8,
    ) -> List[Dict[str, float]]:
        """
        Return full score dicts for every text in the batch.

        Returns:
            List[Dict[str, float]] — one dict per input text.
        """
        candidate_labels = labels or self.default_labels
        all_scores: list[Dict[str, float]] = []

        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            batch_results = self._pipe(chunk, candidate_labels=candidate_labels)
            if isinstance(batch_results, list):
                for r in batch_results:
                    all_scores.append(dict(zip(r["labels"], r["scores"])))
            else:
                all_scores.append(
                    dict(zip(batch_results["labels"], batch_results["scores"]))
                )

        return all_scores


# =============================================================================
# Singleton factory
# =============================================================================

_intent_model: IntentModel | None = None


def get_intent_model() -> IntentModel:
    """Return (or lazily create) the module-level IntentModel singleton."""
    global _intent_model
    if _intent_model is None:
        _intent_model = IntentModel()
    return _intent_model
