"""
download_models.py — AISecOps Model Download Utility
=====================================================
Downloads all required models if they do not already exist locally.

    python scripts/download_models.py

Two categories of models are handled:

1. Public HuggingFace models (embeddings, sentiment)
   Always downloaded from the HuggingFace Hub.

2. Project-trained models (fusion, trajectory, anomaly)
   Downloaded from YOUR HuggingFace model repo.
   Set AISECOPS_MODELS_REPO=<username>/aisecops-models in .env
   (or as an environment variable) before running this script.

   If AISECOPS_MODELS_REPO is not set, this step is skipped and the
   script prints upload instructions so you can host them yourself.

Upload your finetuned models once (from the machine where you trained them):

    huggingface-cli login
    huggingface-cli upload <username>/aisecops-models \\
        models_backup/trajectory_model_best.pt  trajectory_model_best.pt
    huggingface-cli upload <username>/aisecops-models \\
        models_backup/trajectory_model_final.pt trajectory_model_final.pt
    huggingface-cli upload <username>/aisecops-models \\
        models/isolation_forest.pkl             isolation_forest.pkl
    huggingface-cli upload <username>/aisecops-models \\
        models/fusion_model.pt                  fusion_model.pt
    huggingface-cli upload <username>/aisecops-models \\
        models/fusion_threshold.json            fusion_threshold.json

Then set in .env:

    AISECOPS_MODELS_REPO=<username>/aisecops-models

After that, `python scripts/download_models.py` handles everything automatically.

Alternatively, attach the files as GitHub Release assets and set:

    AISECOPS_MODELS_BASE_URL=https://github.com/<org>/aisecops/releases/download/v1.0.0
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

# ── 1. Public HuggingFace models ──────────────────────────────────────────────
PUBLIC_MODELS = [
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

# ── 2. Project-trained model files ────────────────────────────────────────────
# These are the models YOU trained/finetuned.  They are stored in a separate
# HuggingFace repo (or GitHub Releases) that you control.
#
# Set AISECOPS_MODELS_REPO=<username>/aisecops-models  in your .env
# to enable automatic download.
TRAINED_MODELS = [
    {
        "filename": "trajectory_model_best.pt",
        "local_path": MODELS_DIR / "trajectory_model_best.pt",
        "description": "Trajectory model — session-level escalation detector",
    },
    {
        "filename": "trajectory_model_final.pt",
        "local_path": MODELS_DIR / "trajectory_model_final.pt",
        "description": "Trajectory model (final checkpoint)",
    },
    {
        "filename": "isolation_forest.pkl",
        "local_path": MODELS_DIR / "isolation_forest.pkl",
        "description": "IsolationForest — anomaly detector",
    },
    {
        "filename": "fusion_model.pt",
        "local_path": MODELS_DIR / "fusion_model.pt",
        "description": "Fusion MLP — combines all model scores",
    },
    {
        "filename": "fusion_threshold.json",
        "local_path": MODELS_DIR / "fusion_threshold.json",
        "description": "Fusion threshold configuration",
    },
]


def _hf_file_exists(local_dir: Path) -> bool:
    """Return True if the HF snapshot directory contains a config.json."""
    return (local_dir / "config.json").exists()


def download_hf_model(repo_id: str, local_dir: Path, description: str) -> None:
    """Download a HuggingFace model snapshot."""
    if _hf_file_exists(local_dir):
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
        log.error("huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)
    except Exception as exc:
        log.error("  [FAIL] %s — %s", repo_id, exc)
        if "401" in str(exc) or "gated" in str(exc).lower():
            log.error("         Gated model — set HF_TOKEN in your .env file.")
        sys.exit(1)


def download_trained_model_hf(repo_id: str, filename: str, local_path: Path, description: str) -> None:
    """Download a single file from a HuggingFace repo (your trained models)."""
    if local_path.exists():
        log.info("  [SKIP] %s — already present", filename)
        return

    log.info("  [DOWN] %s — %s", filename, description)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import hf_hub_download

        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_path.parent),
            token=HF_TOKEN or None,
        )
        # hf_hub_download may put the file in a subfolder — move it if needed
        downloaded_path = Path(downloaded)
        if downloaded_path != local_path and downloaded_path.exists():
            downloaded_path.rename(local_path)

        log.info("  [OK]   %s → %s", filename, local_path)
    except ImportError:
        log.error("huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)
    except Exception as exc:
        log.error("  [FAIL] %s — %s", filename, exc)
        raise


def download_trained_model_url(base_url: str, filename: str, local_path: Path, description: str) -> None:
    """Download a single model file from a direct URL (e.g. GitHub Releases)."""
    if local_path.exists():
        log.info("  [SKIP] %s — already present", filename)
        return

    url = f"{base_url.rstrip('/')}/{filename}"
    log.info("  [DOWN] %s from %s", filename, url)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import urllib.request
        urllib.request.urlretrieve(url, str(local_path))
        log.info("  [OK]   %s → %s", filename, local_path)
    except Exception as exc:
        log.error("  [FAIL] %s — %s", filename, exc)
        raise


def main() -> None:
    log.info("=" * 60)
    log.info("AISecOps — Model Download Utility")
    log.info("=" * 60)
    log.info("Models directory: %s", MODELS_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Public HuggingFace models ────────────────────────────────────
    log.info("")
    log.info("── Public HuggingFace models ────────────────────────────")
    for spec in PUBLIC_MODELS:
        download_hf_model(**spec)

    # ── Step 2: Project-trained models ───────────────────────────────────────
    log.info("")
    log.info("── Project-trained models ───────────────────────────────")

    hf_repo = os.getenv("AISECOPS_MODELS_REPO", "").strip()
    base_url = os.getenv("AISECOPS_MODELS_BASE_URL", "").strip()

    if hf_repo:
        log.info("  Source: HuggingFace repo '%s'", hf_repo)
        for spec in TRAINED_MODELS:
            try:
                download_trained_model_hf(
                    repo_id=hf_repo,
                    filename=spec["filename"],
                    local_path=spec["local_path"],
                    description=spec["description"],
                )
            except Exception:
                log.warning("  Skipping %s (download failed)", spec["filename"])

    elif base_url:
        log.info("  Source: URL base '%s'", base_url)
        for spec in TRAINED_MODELS:
            try:
                download_trained_model_url(
                    base_url=base_url,
                    filename=spec["filename"],
                    local_path=spec["local_path"],
                    description=spec["description"],
                )
            except Exception:
                log.warning("  Skipping %s (download failed)", spec["filename"])

    else:
        log.warning("")
        log.warning("  AISECOPS_MODELS_REPO is not set — skipping trained models.")
        log.warning("")
        log.warning("  To make your finetuned models downloadable:")
        log.warning("")
        log.warning("  1. Upload to HuggingFace (run once, on your training machine):")
        log.warning("       huggingface-cli login")
        for spec in TRAINED_MODELS:
            log.warning(
                "       huggingface-cli upload <username>/aisecops-models"
                "  models_backup/%s  %s",
                spec["filename"], spec["filename"],
            )
        log.warning("")
        log.warning("  2. Add to your .env:")
        log.warning("       AISECOPS_MODELS_REPO=<username>/aisecops-models")
        log.warning("")
        log.warning("  OR, attach files to a GitHub Release and set:")
        log.warning("       AISECOPS_MODELS_BASE_URL=https://github.com/<org>/aisecops/releases/download/v1.0.0")

    log.info("")
    log.info("=" * 60)
    log.info("Done.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
