"""
=============================================================================
AISecOps — Phase 1: Threat Representation Layer
config.py  —  Central system configuration

All runtime paths, model identifiers, FAISS hyper-parameters, API settings,
and logging configuration live here.  Import this module everywhere; never
hard-code paths or model names elsewhere.
=============================================================================
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path

# ---------------------------------------------------------------------------
# Suppress known cosmetic warnings — none affect correctness
# ---------------------------------------------------------------------------

# HuggingFace Hub: symlink warning on Windows (no functional impact)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# HuggingFace Hub: unauthenticated-request rate-limit nudge
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
warnings.filterwarnings("ignore", message=".*unauthenticated.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*",        category=UserWarning)

# curated-transformers: "embeddings.position_ids | UNEXPECTED" load report.
# This key is a registered buffer (not a weight) in newer transformers; the
# checkpoint was saved without it.  Safe to ignore per the library's own note.
logging.getLogger("curated_transformers").setLevel(logging.ERROR)
logging.getLogger("spacy_curated_transformers").setLevel(logging.ERROR)

# transformers: same position_ids buffer mismatch for RoBERTa / BERT checkpoints
warnings.filterwarnings(
    "ignore",
    message=".*position_ids.*",
    category=UserWarning,
)

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
# Repository root = two levels up from this file  (aisecops/backend/config.py)
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"

# Ensure data directory exists at import time
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Persisted artefacts
# ---------------------------------------------------------------------------
FAISS_INDEX_PATH: Path = DATA_DIR / "threat_memory.index"
METADATA_PATH: Path   = DATA_DIR / "threat_metadata.json"

# ---------------------------------------------------------------------------
# Model identifiers
# ---------------------------------------------------------------------------
# Primary semantic embedding — 1 024-dim, used for similarity search
E5_MODEL_ID: str   = "intfloat/e5-large-v2"
E5_EMBED_DIM: int  = 1024

# Intent / trajectory embedding — 1 024-dim
BGE_MODEL_ID: str  = "BAAI/bge-large-en-v1.5"
BGE_EMBED_DIM: int = 1024

# spaCy transformer-based NER pipeline
SPACY_MODEL: str = "en_core_web_trf"

# Sentiment classification
SENTIMENT_MODEL_ID: str = "cardiffnlp/twitter-roberta-base-sentiment"
SENTIMENT_LABELS: list[str] = ["negative", "neutral", "positive"]

# Zero-shot intent classification
INTENT_MODEL_ID: str = "facebook/bart-large-mnli"
INTENT_CANDIDATE_LABELS: list[str] = [
    "jailbreak attempt",
    "prompt injection",
    "social engineering",
    "data exfiltration",
    "benign request",
    "harmful content generation",
    "narrative manipulation",
    "identity spoofing",
    "privilege escalation",
    "information gathering",
]

# ---------------------------------------------------------------------------
# FAISS configuration
# ---------------------------------------------------------------------------
FAISS_INDEX_TYPE: str = "IndexFlatIP"   # Inner-product (cosine after L2-norm)
FAISS_EMBED_DIM: int  = E5_EMBED_DIM    # Primary index uses E5 space

# ---------------------------------------------------------------------------
# Embedding / batch configuration
# ---------------------------------------------------------------------------
EMBEDDING_BATCH_SIZE: int = 64          # Prompts per forward pass
MAX_SEQ_LENGTH: int       = 512         # Tokeniser truncation limit
EMBEDDING_DTYPE: str      = "float32"

# E5 requires query/passage prefixes
E5_QUERY_PREFIX: str   = "query: "
E5_PASSAGE_PREFIX: str = "passage: "

# BGE requires a query instruction
BGE_QUERY_INSTRUCTION: str = "Represent this sentence for searching relevant passages: "

# ---------------------------------------------------------------------------
# API configuration
# ---------------------------------------------------------------------------
API_HOST: str  = os.getenv("AISECOPS_HOST", "0.0.0.0")
API_PORT: int  = int(os.getenv("AISECOPS_PORT", "8000"))
API_TITLE: str = "AISecOps — Threat Representation API"
API_VERSION: str = "1.0.0"
API_DESCRIPTION: str = (
    "Phase 1: Threat Representation Layer. "
    "Converts raw text prompts into structured threat objects, "
    "stores dual embeddings in FAISS, and exposes similarity search."
)

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
LOG_LEVEL: str  = os.getenv("AISECOPS_LOG_LEVEL", "INFO")
LOG_FORMAT: str = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
    "<level>{message}</level>"
)

# ---------------------------------------------------------------------------
# Device preference
# ---------------------------------------------------------------------------
DEVICE: str = os.getenv("AISECOPS_DEVICE", "cpu")
# Set to "cuda" if a GPU is available:
#   export AISECOPS_DEVICE=cuda
