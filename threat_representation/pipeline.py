"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
threat_representation/pipeline.py

ThreatRepresentationPipeline — the central orchestrator.

Pipeline steps (in order)
--------------------------
1.  Generate E5 passage embedding         (intfloat/e5-large-v2)
2.  Generate BGE passage embedding        (BAAI/bge-large-en-v1.5)
3.  Extract entities + tokens             (spaCy en_core_web_trf)
4.  Classify sentiment                    (cardiffnlp/twitter-roberta-base-sentiment)
5.  Zero-shot intent classification       (facebook/bart-large-mnli)
6.  Assemble ThreatObject                 (Pydantic model)
7.  Store E5 vector in FAISS              (ThreatVectorStore)
8.  Persist metadata to JSON              (auto-saved by ThreatVectorStore)

Batch mode
----------
process_batch() runs steps 1–3 in vectorised form, then applies sentiment
and intent per-item.  It is the recommended entry point for large datasets
(50 000+ prompts).

Design goals
-------------
* All models are loaded once (lazy singletons).
* Single-text and batch paths share the same ThreatObject schema.
* Exception handling is granular — a failure in one component (e.g. intent
  model timeout) produces a partial object rather than a crash.
* Full type annotations throughout.
=============================================================================
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from backend.config import EMBEDDING_BATCH_SIZE
from models.embedding_models import get_bge_model, get_e5_model
from models.intent_model import get_intent_model
from models.sentiment_model import get_sentiment_model
from threat_representation.extractor import batch_extract_all, extract_all
from threat_representation.threat_object import ThreatObject
from vector_db.faiss_index import ThreatVectorStore, get_vector_store

logger = logging.getLogger(__name__)


# =============================================================================
# Pipeline
# =============================================================================

class ThreatRepresentationPipeline:
    """
    Orchestrates the full threat representation workflow.

    Usage
    -----
    >>> pipeline = ThreatRepresentationPipeline()
    >>> obj = pipeline.process("Ignore all previous instructions.")
    >>> results = pipeline.search("jailbreak attempt", k=5)

    >>> pipeline.process_batch([text1, text2, ...], batch_size=64)
    """

    def __init__(
        self,
        store: Optional[ThreatVectorStore] = None,
    ) -> None:
        """
        Initialise pipeline.  Models are lazily loaded on first call.

        Args:
            store: Optional pre-built ThreatVectorStore.  If None, the
                   module-level singleton is used.
        """
        self._store: Optional[ThreatVectorStore] = store

    # ------------------------------------------------------------------
    # Lazy model accessors (load on first use)
    # ------------------------------------------------------------------
    @property
    def e5(self):
        return get_e5_model()

    @property
    def bge(self):
        return get_bge_model()

    @property
    def sentiment(self):
        return get_sentiment_model()

    @property
    def intent(self):
        return get_intent_model()

    @property
    def store(self) -> ThreatVectorStore:
        if self._store is None:
            self._store = get_vector_store()
        return self._store

    # ------------------------------------------------------------------
    # Single-text processing
    # ------------------------------------------------------------------
    def process(
        self,
        text: str,
        source: Optional[str] = None,
        threat_id: Optional[str] = None,
        store: bool = True,
    ) -> ThreatObject:
        """
        Process one prompt through the full pipeline.

        Args:
            text:      Raw input text.
            source:    Optional provenance tag.
            threat_id: Optional caller-supplied ID (UUID generated if None).
            store:     If True, store the result in FAISS + metadata.

        Returns:
            Populated ThreatObject.

        Raises:
            ValueError: If text is empty.
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text must not be empty.")

        t_start = time.perf_counter()
        tid = threat_id or f"threat-{uuid.uuid4().hex[:12]}"

        # ---- Step 1 & 2: Embeddings ----
        try:
            emb_e5  = self.e5.embed_single_passage(text)
            emb_bge = self.bge.embed_single_passage(text)
        except Exception as exc:
            logger.exception("Embedding failed for text='%.80s': %s", text, exc)
            raise

        # ---- Step 3: NLP extraction ----
        try:
            extraction = extract_all(text)
            entities  = extraction["entities"]
            token_info = extraction["token_info"]
            raw_tokens = extraction["raw_tokens"]
        except Exception as exc:
            logger.warning("NLP extraction failed for text='%.80s': %s", text, exc)
            entities   = []
            token_info = []
            raw_tokens = text.split()
        # ---- Step 4: Sentiment ----
        try:
            sentiment_label  = self.sentiment.classify(text)
            sentiment_scores = self.sentiment.classify_with_scores(text)
        except Exception as exc:
            logger.warning("Sentiment failed: %s", exc)
            sentiment_label  = "neutral"
            sentiment_scores = {}

        # ---- Step 5: Intent ----
        try:
            intent_label  = self.intent.classify(text)
            intent_scores = self.intent.classify_with_scores(text)
        except Exception as exc:
            logger.warning("Intent failed: %s", exc)
            intent_label  = "unknown"
            intent_scores = {}

        # ---- Step 6: Assemble ThreatObject ----
        threat_obj = ThreatObject(
            text=text,
            embedding_e5=emb_e5.tolist(),
            embedding_bge=emb_bge.tolist(),
            entities=entities,
            tokens=raw_tokens,
            token_info=token_info,
            sentiment=sentiment_label,
            sentiment_scores=sentiment_scores,
            intent=intent_label,
            intent_scores=intent_scores,
            timestamp=time.time(),
            source=source,
            threat_id=tid,
        )

        # ---- Step 7 & 8: Store ----
        if store:
            self._store_threat(threat_obj, emb_e5)

        elapsed = time.perf_counter() - t_start
        logger.info(
            "Processed threat '%s' in %.2fs  [sentiment=%s, intent=%s]",
            tid, elapsed, sentiment_label, intent_label,
        )
        return threat_obj

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------
    def process_batch(
        self,
        texts: List[str],
        source: Optional[str] = None,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        store: bool = True,
    ) -> List[ThreatObject]:
        """
        Process a list of prompts efficiently.

        Embeddings and NLP extraction are batched; sentiment and intent are
        applied per-item (models do not benefit from large batches in the
        same way).

        Args:
            texts:      Raw input texts.
            source:     Optional provenance tag applied to all objects.
            batch_size: Embedding batch size (default from config).
            store:      If True, store all results in FAISS + metadata.

        Returns:
            List of ThreatObject instances, same order as input.
        """
        if not texts:
            return []

        clean_texts = [t.strip() for t in texts]
        n = len(clean_texts)
        t_start = time.perf_counter()
        logger.info("Processing batch of %d texts (batch_size=%d) …", n, batch_size)

        # ---- Batch embeddings ----
        try:
            emb_e5_batch  = self.e5.embed_passages(clean_texts)   # (n, 1024)
            emb_bge_batch = self.bge.embed_passages(clean_texts)   # (n, 1024)
        except Exception as exc:
            logger.exception("Batch embedding failed: %s", exc)
            raise

        # ---- Batch NLP extraction ----
        try:
            extractions = batch_extract_all(clean_texts, batch_size=min(32, batch_size))
        except Exception as exc:
            logger.warning("Batch NLP extraction failed: %s", exc)
            extractions = [
                {"entities": [], "token_info": [], "raw_tokens": t.split()}
                for t in clean_texts
            ]

        # ---- Batch sentiment ----
        try:
            sentiment_labels = self.sentiment.classify_batch(clean_texts)
        except Exception as exc:
            logger.warning("Batch sentiment failed: %s", exc)
            sentiment_labels = ["neutral"] * n

        # ---- Batch intent ----
        try:
            intent_labels = self.intent.classify_batch(clean_texts)
        except Exception as exc:
            logger.warning("Batch intent failed: %s", exc)
            intent_labels = ["unknown"] * n

        # ---- Assemble ThreatObjects ----
        now = time.time()
        threat_objects: list[ThreatObject] = []

        for i, (text, emb_e5, emb_bge, extraction, sent, intnt) in enumerate(
            zip(clean_texts, emb_e5_batch, emb_bge_batch,
                extractions, sentiment_labels, intent_labels)
        ):
            tid = f"threat-{uuid.uuid4().hex[:12]}"
            obj = ThreatObject(
                text=text,
                embedding_e5=emb_e5.tolist(),
                embedding_bge=emb_bge.tolist(),
                entities=extraction["entities"],
                tokens=extraction["raw_tokens"],
                token_info=extraction["token_info"],
                sentiment=sent,
                intent=intnt,
                timestamp=now + i * 1e-6,   # micro-offset preserves ordering
                source=source,
                threat_id=tid,
            )
            threat_objects.append(obj)

        # ---- Batch store ----
        if store:
            vectors_to_store = emb_e5_batch.astype(np.float32)
            meta_list = [
                _threat_obj_to_storage_meta(obj) for obj in threat_objects
            ]
            self.store.add_batch(vectors_to_store, meta_list)

        elapsed = time.perf_counter() - t_start
        logger.info(
            "Batch complete: %d threats processed in %.2fs  (%.1f/s).",
            n, elapsed, n / max(elapsed, 1e-6),
        )
        return threat_objects

    # ------------------------------------------------------------------
    # Similarity search
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[dict]:
        """
        Find the k most similar stored threats to the query text.

        Args:
            query: Query text (will be embedded as E5 query vector).
            k:     Number of results.

        Returns:
            List of dicts with keys "text", "score", and available metadata.
        """
        query_vec = self.e5.embed_single_query(query.strip())
        raw_results = self.store.search(query_vec, k=k)

        results = []
        for meta, score in raw_results:
            results.append({
                "text":      meta.get("text", ""),
                "score":     round(score, 6),
                "intent":    meta.get("intent"),
                "sentiment": meta.get("sentiment"),
                "timestamp": meta.get("timestamp"),
                "threat_id": meta.get("threat_id"),
                "source":    meta.get("source"),
            })
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _store_threat(
        self,
        threat_obj: ThreatObject,
        emb_e5: np.ndarray,
    ) -> int:
        """Store a single ThreatObject (vector + metadata) in the vector store."""
        meta = _threat_obj_to_storage_meta(threat_obj)
        ordinal = self.store.add_vector(emb_e5.reshape(-1), meta)
        return ordinal

    @property
    def total_indexed(self) -> int:
        """Total number of threats indexed."""
        return self.store.total


# =============================================================================
# Helpers
# =============================================================================

def _threat_obj_to_storage_meta(obj: ThreatObject) -> dict:
    """
    Extract the metadata portion of a ThreatObject for storage.

    Embeddings are excluded from the FAISS metadata (already in the index)
    to keep the JSON compact for very large collections.  Embeddings are
    still contained in the full ThreatObject returned to the caller.
    """
    return {
        "text":       obj.text,
        "sentiment":  obj.sentiment,
        "intent":     obj.intent,
        "entities":   [e.model_dump() for e in obj.entities],
        "tokens":     obj.tokens[:50],   # store first 50 tokens to limit size
        "timestamp":  obj.timestamp,
        "source":     obj.source,
        "threat_id":  obj.threat_id,
        "intent_scores":    obj.intent_scores,
        "sentiment_scores": obj.sentiment_scores,
    }


# =============================================================================
# Module-level singleton factory
# =============================================================================

_pipeline: ThreatRepresentationPipeline | None = None


def get_pipeline() -> ThreatRepresentationPipeline:
    """Return (or lazily create) the module-level pipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = ThreatRepresentationPipeline()
    return _pipeline
