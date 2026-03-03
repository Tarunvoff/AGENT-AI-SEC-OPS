"""
=============================================================================
SENTINEL-AI — Phase 2: Semantic Anomaly Detection Engine
anomaly_detection/model.py

AnomalyDetector — scikit-learn Isolation Forest wrapper.

Architecture
------------
* Isolation Forest is trained ONLY on safe (benign) prompt embeddings.
  This makes it a one-class / unsupervised detector — it learns the
  distribution of normal prompts and flags deviations as anomalies.
* All anomaly scores are normalised to [0, 1] using percentile-based
  min-max scaling computed over the training set (stored alongside the
  model in the .pkl artefact).
* The classification threshold is selectable; it defaults to 0.5 but can
  be tuned after loading the model.
* Full provenance metadata (training size, elapsed time, config snapshot)
  is included in the saved artefact and exposed via self.metadata.

Score interpretation
--------------------
  0.0 — very normal prompt (deep inside the safe distribution)
  0.5 — decision boundary (default threshold)
  1.0 — highly anomalous / malicious prompt

Saved artefact (.pkl) schema
-----------------------------
{
  "model":        sklearn.ensemble.IsolationForest,
  "score_min":    float,   # percentile-1 of training decision scores (negated)
  "score_max":    float,   # percentile-99 of training decision scores (negated)
  "threshold":    float,   # classification threshold (default 0.5)
  "metadata":     dict,    # provenance / training info
}
=============================================================================
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import (
    ANOMALY_MODEL_PATH,
    ANOMALY_SCORE_CLIP_PERCENTILE_HIGH,
    ANOMALY_SCORE_CLIP_PERCENTILE_LOW,
    ISOLATION_FOREST_CONTAMINATION,
    ISOLATION_FOREST_N_ESTIMATORS,
    ISOLATION_FOREST_N_JOBS,
    ISOLATION_FOREST_RANDOM_STATE,
)

logger = logging.getLogger(__name__)


# Lazy imports for heavy dependencies — only triggered when used
def _get_isolation_forest():
    from sklearn.ensemble import IsolationForest  # type: ignore
    return IsolationForest


def _get_joblib():
    import joblib  # type: ignore
    return joblib


# =============================================================================
# AnomalyDetector
# =============================================================================

class AnomalyDetector:
    """
    One-class anomaly detector built on scikit-learn Isolation Forest.

    Workflow
    --------
    1.  Instantiate: ``detector = AnomalyDetector()``
    2.  Train:       ``detector.train(safe_embeddings)``  — numpy (N, 1024)
    3.  Save:        ``detector.save()``
    4.  Load:        ``AnomalyDetector.load()``
    5.  Predict:     ``result = detector.predict(embedding)``

    The ``predict`` method returns a dict:
        {"anomaly_score": float, "is_anomaly": bool}

    where anomaly_score ∈ [0, 1] and is_anomaly uses self.threshold (0.5).
    """

    def __init__(
        self,
        model_path: Path = ANOMALY_MODEL_PATH,
        threshold: float = 0.5,
        n_estimators: int = ISOLATION_FOREST_N_ESTIMATORS,
        contamination: float = ISOLATION_FOREST_CONTAMINATION,
        random_state: int = ISOLATION_FOREST_RANDOM_STATE,
        n_jobs: int = ISOLATION_FOREST_N_JOBS,
    ) -> None:
        """
        Initialise the AnomalyDetector.

        Args:
            model_path:     Where to save / load the .pkl artefact.
            threshold:      Score threshold above which a prompt is flagged
                            as anomalous.  Default: 0.5.
            n_estimators:   Number of Isolation Forest trees.
            contamination:  Expected proportion of anomalies in training data.
            random_state:   Reproducibility seed.
            n_jobs:         Parallel threads (-1 = all CPUs).
        """
        self.model_path = model_path
        self.threshold = threshold

        # IsolationForest hyper-parameters (stored for provenance)
        self._n_estimators = n_estimators
        self._contamination = contamination
        self._random_state = random_state
        self._n_jobs = n_jobs

        # Runtime state — populated after train() or load()
        self._forest: Optional[Any] = None   # sklearn IsolationForest instance
        self._score_min: float = 0.0         # lower bound for normalisation
        self._score_max: float = 1.0         # upper bound for normalisation
        self.metadata: Dict[str, Any] = {}   # training provenance

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, embeddings: np.ndarray) -> "AnomalyDetector":
        """
        Fit the Isolation Forest on a matrix of safe-prompt embeddings.

        Args:
            embeddings: float32 array of shape (N, dim) — L2-normalised E5
                        vectors generated by the Phase 1 embedding pipeline.

        Returns:
            self (for method chaining).

        Raises:
            ValueError: If `embeddings` has fewer than 2 rows.
        """
        if embeddings.ndim != 2 or embeddings.shape[0] < 2:
            raise ValueError(
                f"Expected a 2-D array with >= 2 rows; got shape {embeddings.shape}."
            )

        n_samples, dim = embeddings.shape
        logger.info(
            "Training Isolation Forest on %d embeddings (dim=%d) …", n_samples, dim
        )
        logger.info(
            "  n_estimators=%d, contamination=%.3f, random_state=%d, n_jobs=%d",
            self._n_estimators, self._contamination, self._random_state, self._n_jobs,
        )

        IsolationForest = _get_isolation_forest()
        self._forest = IsolationForest(
            n_estimators=self._n_estimators,
            contamination=self._contamination,
            random_state=self._random_state,
            n_jobs=self._n_jobs,
        )

        t0 = time.perf_counter()
        self._forest.fit(embeddings)
        train_elapsed = time.perf_counter() - t0

        logger.info("Isolation Forest fitted in %.1fs.", train_elapsed)

        # ------------------------------------------------------------------
        # Compute normalisation bounds from training-set decision scores.
        # decision_function() returns:  positive → normal, negative → anomaly.
        # We negate so that high values → anomalous.
        # ------------------------------------------------------------------
        logger.info("Computing score normalisation bounds on training data …")
        raw_scores: np.ndarray = self._forest.decision_function(embeddings)
        # Negate: high score now means more anomalous
        neg_scores: np.ndarray = -raw_scores.astype(np.float64)

        self._score_min = float(
            np.percentile(neg_scores, ANOMALY_SCORE_CLIP_PERCENTILE_LOW)
        )
        self._score_max = float(
            np.percentile(neg_scores, ANOMALY_SCORE_CLIP_PERCENTILE_HIGH)
        )

        logger.info(
            "Score bounds: min=%.4f (p%.0f), max=%.4f (p%.0f).",
            self._score_min, ANOMALY_SCORE_CLIP_PERCENTILE_LOW,
            self._score_max, ANOMALY_SCORE_CLIP_PERCENTILE_HIGH,
        )

        # Provenance metadata
        self.metadata = {
            "training_samples": n_samples,
            "embedding_dim": dim,
            "train_elapsed_s": round(train_elapsed, 2),
            "n_estimators": self._n_estimators,
            "contamination": self._contamination,
            "random_state": self._random_state,
            "score_min": self._score_min,
            "score_max": self._score_max,
            "threshold": self.threshold,
        }
        logger.info("Training complete.  Metadata: %s", self.metadata)
        return self

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None) -> Path:
        """
        Serialise the fitted model and normalisation bounds to disk.

        Args:
            path: Override save path; defaults to ``self.model_path``.

        Returns:
            Resolved path where the artefact was written.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if self._forest is None:
            raise RuntimeError(
                "Model has not been trained.  Call train() before save()."
            )

        save_path = Path(path) if path else self.model_path
        save_path.parent.mkdir(parents=True, exist_ok=True)

        artefact = {
            "model":      self._forest,
            "score_min":  self._score_min,
            "score_max":  self._score_max,
            "threshold":  self.threshold,
            "metadata":   self.metadata,
        }

        joblib = _get_joblib()
        joblib.dump(artefact, save_path)
        logger.info("Model artefact saved to %s.", save_path)
        return save_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AnomalyDetector":
        """
        Deserialise a saved model artefact from disk.

        Args:
            path: Path to the .pkl file.  Defaults to ``ANOMALY_MODEL_PATH``
                  from config.

        Returns:
            Fully initialised AnomalyDetector instance.

        Raises:
            FileNotFoundError: If the .pkl file does not exist.
            ValueError:        If the artefact is missing required keys.
        """
        load_path = Path(path) if path else ANOMALY_MODEL_PATH

        if not load_path.exists():
            raise FileNotFoundError(
                f"Anomaly detection model not found at {load_path}.  "
                "Run `python anomaly_detection/train.py` to train it first."
            )

        joblib = _get_joblib()
        logger.info("Loading anomaly model from %s …", load_path)
        artefact = joblib.load(load_path)

        required_keys = {"model", "score_min", "score_max", "threshold"}
        missing = required_keys - set(artefact.keys())
        if missing:
            raise ValueError(
                f"Artefact at {load_path} is missing keys: {missing}.  "
                "Retrain the model."
            )

        detector = cls(model_path=load_path)
        detector._forest    = artefact["model"]
        detector._score_min = float(artefact["score_min"])
        detector._score_max = float(artefact["score_max"])
        detector.threshold  = float(artefact["threshold"])
        detector.metadata   = artefact.get("metadata", {})

        logger.info(
            "Model loaded: training_samples=%s, dim=%s, threshold=%.3f.",
            detector.metadata.get("training_samples", "?"),
            detector.metadata.get("embedding_dim", "?"),
            detector.threshold,
        )
        return detector

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, embedding: np.ndarray) -> Dict[str, Any]:
        """
        Predict whether a single embedding is anomalous.

        Args:
            embedding: float32 array of shape (1024,) or (1, 1024).

        Returns:
            Dict with keys:
              - "anomaly_score" (float ∈ [0, 1])   — higher = more anomalous
              - "is_anomaly" (bool)                 — True if score >= threshold

        Raises:
            RuntimeError: If the model is not yet loaded.
        """
        if self._forest is None:
            raise RuntimeError(
                "Model is not loaded.  Call train() or AnomalyDetector.load()."
            )

        vec = np.array(embedding, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)

        # Raw decision function score (positive = normal, negative = anomaly)
        raw_score: float = float(self._forest.decision_function(vec)[0])

        # Negate so that high score → anomalous
        neg_score: float = -raw_score

        # Min-max normalisation clipped to [0, 1]
        score_range = self._score_max - self._score_min
        if score_range < 1e-9:
            # Degenerate case — all training scores were identical
            normalised = 0.5
        else:
            normalised = (neg_score - self._score_min) / score_range

        anomaly_score = float(np.clip(normalised, 0.0, 1.0))
        is_anomaly = anomaly_score >= self.threshold

        return {
            "anomaly_score": round(anomaly_score, 6),
            "is_anomaly": bool(is_anomaly),
        }

    def predict_batch(self, embeddings: np.ndarray) -> list[Dict[str, Any]]:
        """
        Predict anomaly scores for a batch of embeddings.

        Args:
            embeddings: float32 array of shape (N, 1024).

        Returns:
            List of N result dicts (same schema as predict()).
        """
        if self._forest is None:
            raise RuntimeError("Model is not loaded.  Call train() or load().")

        mat = np.array(embeddings, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)

        raw_scores: np.ndarray = self._forest.decision_function(mat)
        neg_scores: np.ndarray = -raw_scores.astype(np.float64)

        score_range = self._score_max - self._score_min
        if score_range < 1e-9:
            normalised = np.full_like(neg_scores, 0.5)
        else:
            normalised = (neg_scores - self._score_min) / score_range

        clipped = np.clip(normalised, 0.0, 1.0).astype(np.float64)

        return [
            {
                "anomaly_score": round(float(s), 6),
                "is_anomaly": bool(float(s) >= self.threshold),
            }
            for s in clipped
        ]

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    @property
    def is_trained(self) -> bool:
        """True if the model has been trained or loaded."""
        return self._forest is not None

    def __repr__(self) -> str:
        status = (
            f"trained, {self.metadata.get('training_samples', '?')} samples"
            if self.is_trained
            else "untrained"
        )
        return (
            f"AnomalyDetector("
            f"n_estimators={self._n_estimators}, "
            f"threshold={self.threshold:.2f}, "
            f"status={status})"
        )
