"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
vector_db/faiss_index.py

FAISS vector store for threat embeddings.

Index type: IndexFlatIP  (exact inner-product / cosine similarity after
L2-normalisation).  For production scale (>1M vectors) this can be swapped
to IndexIVFFlat or IndexHNSWFlat without changing the calling interface.

Responsibilities
----------------
* Create / load a FAISS index on disk.
* Add float32 normalised vectors (single or batch).
* Search for k nearest neighbours by inner product (≡ cosine similarity).
* Persist index to disk after each write.
* Provide metadata alignment: FAISS stores vectors by ordinal integer ID;
  we maintain a parallel in-memory mapping  ordinal → metadata dict.

Thread safety
--------------
Index writes are protected by a threading.Lock.  Concurrent reads (search)
are safe because FAISS IndexFlatIP is read-safe from multiple threads.
=============================================================================
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from backend.config import (
    FAISS_EMBED_DIM,
    FAISS_INDEX_PATH,
    METADATA_PATH,
)

logger = logging.getLogger(__name__)


# =============================================================================
# ThreatVectorStore
# =============================================================================

class ThreatVectorStore:
    """
    FAISS-backed vector store with aligned metadata.

    Internal layout
    ---------------
    self._index          : faiss.IndexFlatIP
    self._metadata       : List[Dict]  — one entry per vector (ordinal aligned)
    self._lock           : threading.Lock  (for writes)

    The metadata list is checkpointed to METADATA_PATH (JSON) after every
    add_* call.  The FAISS index is checkpointed to FAISS_INDEX_PATH.

    Parameters
    ----------
    index_path  : Path to FAISS binary  (default from config).
    meta_path   : Path to metadata JSON (default from config).
    dim         : Embedding dimension   (default 1024).
    auto_save   : If True, persist after every write (default True).
    """

    def __init__(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        meta_path:  Path = METADATA_PATH,
        dim: int         = FAISS_EMBED_DIM,
        auto_save: bool  = True,
    ) -> None:
        self._index_path = Path(index_path)
        self._meta_path  = Path(meta_path)
        self._dim        = dim
        self._auto_save  = auto_save
        self._lock       = threading.Lock()

        self._index:    faiss.IndexFlatIP
        self._metadata: list[dict]

        self._load_or_create()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------
    def _load_or_create(self) -> None:
        """Load existing index + metadata from disk, or create fresh ones."""
        # ---- FAISS index ----
        if self._index_path.exists():
            logger.info("Loading FAISS index from %s …", self._index_path)
            self._index = faiss.read_index(str(self._index_path))
            logger.info(
                "FAISS index loaded  (%d vectors, dim=%d).",
                self._index.ntotal, self._dim,
            )
        else:
            logger.info(
                "No existing FAISS index found. Creating IndexFlatIP (dim=%d).",
                self._dim,
            )
            self._index_path.parent.mkdir(parents=True, exist_ok=True)
            self._index = faiss.IndexFlatIP(self._dim)

        # ---- Metadata ----
        if self._meta_path.exists():
            logger.info("Loading threat metadata from %s …", self._meta_path)
            with self._meta_path.open("r", encoding="utf-8") as fh:
                self._metadata = json.load(fh)
            logger.info("%d metadata records loaded.", len(self._metadata))
        else:
            logger.info(
                "No existing metadata file found. Starting with empty store."
            )
            self._metadata = []

        # Sanity check: index and metadata must be aligned
        if self._index.ntotal != len(self._metadata):
            logger.warning(
                "FAISS index (%d) and metadata (%d) are misaligned. "
                "Metadata will be truncated / padded.",
                self._index.ntotal, len(self._metadata),
            )
            self._metadata = self._metadata[: self._index.ntotal]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self) -> None:
        """Persist FAISS index and metadata JSON to disk."""
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_path))
        with self._meta_path.open("w", encoding="utf-8") as fh:
            json.dump(self._metadata, fh, indent=2, ensure_ascii=False)
        logger.debug(
            "Persisted %d vectors → %s | %d records → %s",
            self._index.ntotal, self._index_path,
            len(self._metadata), self._meta_path,
        )

    # ------------------------------------------------------------------
    # Write API
    # ------------------------------------------------------------------
    def add_vector(
        self,
        vector: np.ndarray,
        metadata: Dict[str, Any],
    ) -> int:
        """
        Add a single embedding vector with associated metadata.

        Args:
            vector:   float32 array of shape (dim,) or (1, dim). Must be
                      L2-normalised for cosine semantics.
            metadata: Arbitrary JSON-serialisable dict stored alongside.

        Returns:
            Ordinal index of the stored vector (0-based).
        """
        vec = self._to_float32_2d(vector)  # (1, dim)
        self._validate_dim(vec)

        with self._lock:
            self._index.add(vec)
            self._metadata.append(metadata)
            ordinal = self._index.ntotal - 1

        if self._auto_save:
            self.save()

        logger.debug("Added vector at ordinal %d.", ordinal)
        return ordinal

    def add_batch(
        self,
        vectors: np.ndarray,
        metadata_list: List[Dict[str, Any]],
    ) -> List[int]:
        """
        Add a batch of embedding vectors with their metadata.

        Args:
            vectors:       float32 array of shape (n, dim).
            metadata_list: List of n metadata dicts.

        Returns:
            List of ordinal indices for the added vectors.
        """
        if len(vectors) != len(metadata_list):
            raise ValueError(
                f"vectors ({len(vectors)}) and metadata_list "
                f"({len(metadata_list)}) must have equal length."
            )

        vecs = self._to_float32_2d(vectors)
        self._validate_dim(vecs)

        start_ordinal: int
        with self._lock:
            start_ordinal = self._index.ntotal
            self._index.add(vecs)
            self._metadata.extend(metadata_list)

        if self._auto_save:
            self.save()

        ordinals = list(range(start_ordinal, start_ordinal + len(vectors)))
        logger.debug("Batch added %d vectors (ordinals %d–%d).",
                     len(vectors), ordinals[0], ordinals[-1])
        return ordinals

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 5,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """
        Find the k nearest neighbours by inner product (cosine after L2-norm).

        Args:
            query_vector: float32 array of shape (dim,) or (1, dim).
            k:            Number of results to return.

        Returns:
            List of (metadata_dict, score) tuples, ranked by score descending.
            Returns fewer than k results if the index has fewer vectors.
        """
        if self._index.ntotal == 0:
            logger.warning("Search called on empty index. Returning no results.")
            return []

        qvec = self._to_float32_2d(query_vector)  # (1, dim)
        self._validate_dim(qvec)
        k_eff = min(k, self._index.ntotal)

        scores_arr, ids_arr = self._index.search(qvec, k_eff)
        scores = scores_arr[0].tolist()
        ids    = ids_arr[0].tolist()

        results: list[Tuple[Dict[str, Any], float]] = []
        for ordinal, score in zip(ids, scores):
            if ordinal == -1:   # FAISS sentinel for "no result"
                continue
            meta = self._metadata[ordinal]
            results.append((meta, float(score)))

        return results

    def search_batch(
        self,
        query_vectors: np.ndarray,
        k: int = 5,
    ) -> List[List[Tuple[Dict[str, Any], float]]]:
        """
        Batch similarity search over multiple query vectors.

        Returns:
            List (one per query) of ranked (metadata, score) lists.
        """
        if self._index.ntotal == 0:
            return [[] for _ in range(len(query_vectors))]

        qvecs = self._to_float32_2d(query_vectors)
        k_eff = min(k, self._index.ntotal)

        scores_arr, ids_arr = self._index.search(qvecs, k_eff)
        batch_results: list[list[Tuple[Dict[str, Any], float]]] = []

        for row_scores, row_ids in zip(scores_arr, ids_arr):
            results: list[Tuple[Dict[str, Any], float]] = []
            for ordinal, score in zip(row_ids.tolist(), row_scores.tolist()):
                if ordinal == -1:
                    continue
                results.append((self._metadata[ordinal], float(score)))
            batch_results.append(results)

        return batch_results

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    @property
    def total(self) -> int:
        """Number of vectors currently stored in the index."""
        return self._index.ntotal

    def get_metadata(self, ordinal: int) -> Optional[Dict[str, Any]]:
        """Return the metadata dict for a given ordinal index."""
        if ordinal < 0 or ordinal >= len(self._metadata):
            return None
        return self._metadata[ordinal]

    def get_all_metadata(self) -> List[Dict[str, Any]]:
        """Return a shallow copy of all metadata records."""
        return list(self._metadata)

    def reset(self) -> None:
        """
        Clear all vectors and metadata  (destructive).

        Persists the empty state to disk if auto_save is enabled.
        """
        with self._lock:
            self._index.reset()
            self._metadata.clear()
        if self._auto_save:
            self.save()
        logger.warning("Index and metadata reset to empty state.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _to_float32_2d(arr: np.ndarray) -> np.ndarray:
        """Ensure array is float32 and has shape (n, dim)."""
        arr = np.array(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1-D or 2-D array, got {arr.ndim}-D.")
        return arr

    def _validate_dim(self, arr: np.ndarray) -> None:
        """Raise if the vector dimension does not match the index dimension."""
        if arr.shape[1] != self._dim:
            raise ValueError(
                f"Vector dimension {arr.shape[1]} does not match "
                f"index dimension {self._dim}."
            )


# =============================================================================
# Module-level singleton factory
# =============================================================================

_store: ThreatVectorStore | None = None


def get_vector_store(
    index_path: Path = FAISS_INDEX_PATH,
    meta_path:  Path = METADATA_PATH,
    dim: int         = FAISS_EMBED_DIM,
    auto_save: bool  = True,
) -> ThreatVectorStore:
    """
    Return (or lazily create) the module-level ThreatVectorStore singleton.

    Safe to call multiple times; the store is only initialised once.
    """
    global _store
    if _store is None:
        _store = ThreatVectorStore(
            index_path=index_path,
            meta_path=meta_path,
            dim=dim,
            auto_save=auto_save,
        )
    return _store
