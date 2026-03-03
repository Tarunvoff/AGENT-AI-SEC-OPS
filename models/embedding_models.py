"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
models/embedding_models.py

Dual-embedding engine:
  • Model 1 — intfloat/e5-large-v2       (1 024-dim, primary semantic)
  • Model 2 — BAAI/bge-large-en-v1.5     (1 024-dim, intent trajectory)

Design choices
--------------
* Both models are loaded once and held in memory as singletons (module-level
  instances created on first import of get_embedding_models()).
* Embeddings are produced via the HuggingFace transformers API directly
  (mean-pooling + L2 normalisation) so we own the exact computation and can
  swap models without changing downstream code.
* All tensors are cast to float32 and normalised before return so that
  inner-product in FAISS is equivalent to cosine similarity.
* Batch processing is first-class: pass a list[str] to embed_batch().
* Thread-safe via Python's GIL (inference only, no state mutation after init).
=============================================================================
"""

from __future__ import annotations

import logging
import sys
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Resolve config regardless of working directory
# ---------------------------------------------------------------------------
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from backend.config import (
    BGE_EMBED_DIM,
    BGE_MODEL_ID,
    BGE_QUERY_INSTRUCTION,
    CUDNN_BENCHMARK,
    DEVICE,
    E5_EMBED_DIM,
    E5_MODEL_ID,
    E5_PASSAGE_PREFIX,
    E5_QUERY_PREFIX,
    EMBEDDING_BATCH_SIZE,
    GPU_EMBEDDING_BATCH_SIZE,
    MAX_SEQ_LENGTH,
    USE_AMP,
)

# ---------------------------------------------------------------------------
# Apply cuDNN AutoTune once at import time (no-op on CPU)
# ---------------------------------------------------------------------------
try:
    import torch as _torch  # noqa: PLC0415
    if _torch.cuda.is_available() and CUDNN_BENCHMARK:
        _torch.backends.cudnn.benchmark = True
        logger.debug("cuDNN benchmark mode enabled.")
except Exception:  # pragma: no cover
    pass

logger = logging.getLogger(__name__)


# =============================================================================
# Low-level helpers
# =============================================================================

def _mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Compute attention-masked mean pooling over the token dimension.

    Args:
        token_embeddings: Shape (batch, seq_len, hidden)
        attention_mask:   Shape (batch, seq_len)

    Returns:
        Tensor of shape (batch, hidden)
    """
    # Expand mask to hidden dimension
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    L2-normalise each row vector in-place and return.

    Args:
        vectors: float32 array of shape (n, dim)

    Returns:
        Same array, normalised row-wise.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)     # avoid div-by-zero
    vectors /= norms
    return vectors


# =============================================================================
# Public model wrappers
# =============================================================================

class E5EmbeddingModel:
    """
    Wrapper around intfloat/e5-large-v2.

    E5 models expect texts to be prefixed:
      • "query: <text>"   — for query / search-time embeddings
      • "passage: <text>" — for passage / index-time embeddings

    Output: float32, L2-normalised, shape (n, 1024)
    """

    def __init__(self, device: str = DEVICE) -> None:
        self.device = device
        self.model_id = E5_MODEL_ID
        self.dim = E5_EMBED_DIM
        # Use larger batches when running on GPU to saturate VRAM
        self.batch_size: int = GPU_EMBEDDING_BATCH_SIZE if "cuda" in device else EMBEDDING_BATCH_SIZE

        logger.info("Loading E5 tokeniser from %s …", self.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        logger.info("Loading E5 model from %s (device=%s) …", self.model_id, self.device)
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info("E5 model loaded  (%d-dim, %d parameters, batch_size=%d).",
                    self.dim, n_params, self.batch_size)
        if "cuda" in self.device:
            vram_alloc = torch.cuda.memory_allocated(self.device) / 1024**3
            vram_res   = torch.cuda.memory_reserved(self.device)  / 1024**3
            logger.info("  VRAM after E5 load: allocated=%.2f GB, reserved=%.2f GB.",
                        vram_alloc, vram_res)

    # ------------------------------------------------------------------
    # Internal forward pass (single batch, already prefixed)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _forward(self, texts: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        # AMP autocast: runs transformer in float16 on CUDA Tensor Cores
        # (~1.5–2× faster with negligible embedding accuracy loss).
        # On CPU autocast is a no-op.
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if USE_AMP and "cuda" in self.device
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            outputs = self.model(**encoded)

        embeddings = _mean_pool(outputs.last_hidden_state.float(), encoded["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().float().numpy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def embed_queries(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of query strings (search time).

        Returns float32 array of shape (len(texts), 1024).
        """
        prefixed = [E5_QUERY_PREFIX + t.strip() for t in texts]
        return self._embed_in_batches(prefixed)

    def embed_passages(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of passage strings (index / storage time).

        Returns float32 array of shape (len(texts), 1024).
        """
        prefixed = [E5_PASSAGE_PREFIX + t.strip() for t in texts]
        return self._embed_in_batches(prefixed)

    def embed_single_query(self, text: str) -> np.ndarray:
        """Convenience wrapper for a single query string. Returns shape (1024,)."""
        return self.embed_queries([text])[0]

    def embed_single_passage(self, text: str) -> np.ndarray:
        """Convenience wrapper for a single passage string. Returns shape (1024,)."""
        return self.embed_passages([text])[0]

    def _embed_in_batches(self, texts: List[str]) -> np.ndarray:
        """Process a variable-length list in device-aware fixed-size batches."""
        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            batch_emb = self._forward(batch)
            all_embeddings.append(batch_emb)
        result = np.vstack(all_embeddings).astype(np.float32)
        return _l2_normalize(result)


class BGEEmbeddingModel:
    """
    Wrapper around BAAI/bge-large-en-v1.5.

    BGE models perform best when a short instruction is prepended at
    *query* time.  We use the recommended instruction for asymmetric tasks.

    Output: float32, L2-normalised, shape (n, 1024)
    """

    def __init__(self, device: str = DEVICE) -> None:
        self.device = device
        self.model_id = BGE_MODEL_ID
        self.dim = BGE_EMBED_DIM
        self.batch_size: int = GPU_EMBEDDING_BATCH_SIZE if "cuda" in device else EMBEDDING_BATCH_SIZE

        logger.info("Loading BGE tokeniser from %s …", self.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)

        logger.info("Loading BGE model from %s (device=%s) …", self.model_id, self.device)
        self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info("BGE model loaded  (%d-dim, %d parameters, batch_size=%d).",
                    self.dim, n_params, self.batch_size)
        if "cuda" in self.device:
            vram_alloc = torch.cuda.memory_allocated(self.device) / 1024**3
            vram_res   = torch.cuda.memory_reserved(self.device)  / 1024**3
            logger.info("  VRAM after BGE load: allocated=%.2f GB, reserved=%.2f GB.",
                        vram_alloc, vram_res)

    # ------------------------------------------------------------------
    # Internal forward
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _forward(self, texts: List[str]) -> np.ndarray:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            return_tensors="pt",
        ).to(self.device)

        # AMP autocast for GPU Tensor Core acceleration
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if USE_AMP and "cuda" in self.device
            else torch.autocast(device_type="cpu", enabled=False)
        )
        with amp_ctx:
            outputs = self.model(**encoded)

        # BGE uses [CLS] token as the sentence embedding
        cls_embeddings = outputs.last_hidden_state[:, 0, :].float()
        cls_embeddings = F.normalize(cls_embeddings, p=2, dim=1)

        return cls_embeddings.cpu().float().numpy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def embed_queries(self, texts: List[str]) -> np.ndarray:
        """
        Embed query strings with the BGE query instruction prepended.

        Returns float32 array of shape (len(texts), 1024).
        """
        prefixed = [BGE_QUERY_INSTRUCTION + t.strip() for t in texts]
        return self._embed_in_batches(prefixed)

    def embed_passages(self, texts: List[str]) -> np.ndarray:
        """
        Embed passage strings (no prefix required for passages in BGE).

        Returns float32 array of shape (len(texts), 1024).
        """
        return self._embed_in_batches([t.strip() for t in texts])

    def embed_single_query(self, text: str) -> np.ndarray:
        """Returns shape (1024,)."""
        return self.embed_queries([text])[0]

    def embed_single_passage(self, text: str) -> np.ndarray:
        """Returns shape (1024,)."""
        return self.embed_passages([text])[0]

    def _embed_in_batches(self, texts: List[str]) -> np.ndarray:
        all_embeddings: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            batch_emb = self._forward(batch)
            all_embeddings.append(batch_emb)
        result = np.vstack(all_embeddings).astype(np.float32)
        return _l2_normalize(result)


# =============================================================================
# Singleton factory
# =============================================================================

_e5_model: E5EmbeddingModel | None = None
_bge_model: BGEEmbeddingModel | None = None


def get_e5_model() -> E5EmbeddingModel:
    """Return (or lazily create) the module-level E5 singleton."""
    global _e5_model
    if _e5_model is None:
        _e5_model = E5EmbeddingModel()
    return _e5_model


def get_bge_model() -> BGEEmbeddingModel:
    """Return (or lazily create) the module-level BGE singleton."""
    global _bge_model
    if _bge_model is None:
        _bge_model = BGEEmbeddingModel()
    return _bge_model


def get_embedding_models() -> tuple[E5EmbeddingModel, BGEEmbeddingModel]:
    """
    Load both embedding models and return them as a tuple.

    Subsequent calls return the already-loaded singletons (no re-loading).
    """
    return get_e5_model(), get_bge_model()
