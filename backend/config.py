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
# Phase 2 — Anomaly Detection Engine configuration
# ---------------------------------------------------------------------------

# Path for the trained Isolation Forest model
ANOMALY_MODEL_PATH: Path = MODELS_DIR / "isolation_forest.pkl"

# Safe / malicious prompt datasets (JSON)
SAFE_PROMPTS_PATH: Path      = DATA_DIR / "safe_prompts.json"
MALICIOUS_PROMPTS_PATH: Path = DATA_DIR / "malicious_prompts.json"

# Isolation Forest hyper-parameters
ISOLATION_FOREST_N_ESTIMATORS:  int   = 300
ISOLATION_FOREST_CONTAMINATION: float = 0.05
ISOLATION_FOREST_RANDOM_STATE:  int   = 42
ISOLATION_FOREST_N_JOBS:        int   = -1

# Training configuration
ANOMALY_EMBEDDING_DIM: int        = E5_EMBED_DIM   # 1024-dim E5 space
ANOMALY_MIN_TRAINING_SAMPLES: int = 5000           # Minimum safe prompts for training
ANOMALY_TRAINING_BATCH_SIZE: int  = 128            # Embedding batch size during training

# Score normalization — scores outside this percentile window are clipped.
# Computed automatically after training; changing these does not retrain the model.
ANOMALY_SCORE_CLIP_PERCENTILE_LOW:  float = 1.0
ANOMALY_SCORE_CLIP_PERCENTILE_HIGH: float = 99.0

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
# Device — auto-detects CUDA at import time; overrideable via env var.
# ---------------------------------------------------------------------------
def _auto_device() -> str:
    """
    Detect the best available compute device.

    Priority: CUDA (any GPU) → CPU
    Override at any time with the AISECOPS_DEVICE environment variable,
    e.g.  set AISECOPS_DEVICE=cpu  to force CPU even when a GPU is present.
    """
    env_override = os.getenv("AISECOPS_DEVICE")
    if env_override:
        return env_override.lower()
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


DEVICE: str = _auto_device()

# ---------------------------------------------------------------------------
# GPU / AMP (Automatic Mixed Precision) configuration
# ---------------------------------------------------------------------------
# Larger mini-batches saturate VRAM and maximise GPU tensor-core throughput.
# Default 256 is tuned for an RTX 40-series Laptop GPU (8 GB VRAM).
# Lower to 128 for 6 GB cards; raise to 512+ for A100/H100.
GPU_EMBEDDING_BATCH_SIZE: int = int(os.getenv("AISECOPS_GPU_BATCH_SIZE", "256"))

# AMP: run the transformer forward pass in float16 on CUDA while keeping
# FAISS / sklearn inputs in float32.  Gives ~1.5–2× throughput on Tensor Cores
# with negligible accuracy loss for embedding tasks.
USE_AMP: bool = os.getenv("AISECOPS_USE_AMP", "1") == "1"

# cuDNN AutoTune: benchmarks conv algorithms on the first forward pass.
# Optimal for fixed-sequence-length workloads (inference-only).
CUDNN_BENCHMARK: bool = os.getenv("AISECOPS_CUDNN_BENCHMARK", "1") == "1"

# ---------------------------------------------------------------------------
# Ollama LLM configuration
# ---------------------------------------------------------------------------
# Base URL of the locally running Ollama daemon.
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Default model pulled via `ollama pull <model>`.
# Recommended starters: tinyllama, llama3:8b, llama3.2, mistral, phi3, gemma3:4b, deepseek-r1:8b
# NOTE: llama3:8b requires 5.1 GiB RAM; use tinyllama:latest on memory-constrained hosts
OLLAMA_DEFAULT_MODEL: str = os.getenv("OLLAMA_MODEL", "tinyllama:latest")

# HTTP timeout (seconds) for a single LLM completion request.
# Increase for large models or slow hardware.
OLLAMA_TIMEOUT_S: float = float(os.getenv("OLLAMA_TIMEOUT_S", "60"))

# Maximum tokens in the model's response (= num_predict in Ollama).
OLLAMA_MAX_TOKENS: int = int(os.getenv("OLLAMA_MAX_TOKENS", "2048"))

# Sampling temperature — lower = more deterministic.
OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))

# Set to "false" to disable LLM calls without removing the integration.
# The system will fall back to simulation mode when disabled.
OLLAMA_ENABLED: bool = os.getenv("OLLAMA_ENABLED", "true").lower() == "true"
