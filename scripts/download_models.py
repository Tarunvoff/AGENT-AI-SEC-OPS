"""
download_models.py — AISecOps Model Download Utility
=====================================================
Downloads all required HuggingFace models for offline use.
Run once before first launch:

    python scripts/download_models.py

Models downloaded:
  • intfloat/e5-large-v2              → models/e5/
  • BAAI/bge-large-en-v1.5            → models/bge/
  • cardiffnlp/twitter-roberta-base-sentiment → models/sentiment/

Set HF_TOKEN in your .env (or environment) to access gated models.
"""
from __future__ import annotations

import os
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── resolve project root ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# Optional: load .env if python-dotenv is installed
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    log.info("Loaded .env")
except ImportError:
    pass

HF_TOKEN = os.getenv("HF_TOKEN")

# ── model registry ────────────────────────────────────────────────────────────
MODELS = [
    {
        "repo_id": "intfloat/e5-large-v2",
        "local_dir": MODELS_DIR / "e5",
        "description": "E5 Large v2 — primary threat embedding model",
    },
    {
        "repo_id": "BAAI/bge-large-en-v1.5",
        "local_dir": MODELS_DIR / "bge",
        "description": "BGE Large English — secondary threat embedding model",
    },
    {
        "repo_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "local_dir": MODELS_DIR / "sentiment",
        "description": "RoBERTa Sentiment — output sentiment classifier",
    },
]


def _model_exists(local_dir: Path) -> bool:
    """Return True if the model directory contains a config.json (basic check)."""
    return (local_dir / "config.json").exists()


def download_hf_model(repo_id: str, local_dir: Path, description: str) -> None:
    """Download a HuggingFace model using snapshot_download."""
    if _model_exists(local_dir):
        log.info("  [SKIP] %s — already present at %s", repo_id, local_dir)
        return

    log.info("  [DOWN] %s — %s", repo_id, description)
    local_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            token=HF_TOKEN or None,
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
        )
        log.info("  [OK]   %s saved to %s", repo_id, local_dir)
    except ImportError:
        log.error("huggingface_hub is not installed. Run: pip install huggingface_hub")
        sys.exit(1)
    except Exception as exc:
        log.error("  [FAIL] %s — %s", repo_id, exc)
        log.error("         If this is a gated model, set HF_TOKEN in your .env file.")
        sys.exit(1)


def main() -> None:
    log.info("=" * 60)
    log.info("AISecOps — Model Download Utility")
    log.info("=" * 60)
    log.info("Models directory: %s", MODELS_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for spec in MODELS:
        download_hf_model(**spec)

    log.info("=" * 60)
    log.info("All models ready.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
