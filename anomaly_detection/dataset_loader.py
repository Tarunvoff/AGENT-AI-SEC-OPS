"""
=============================================================================
SENTINEL-AI — Phase 2: Semantic Anomaly Detection Engine
anomaly_detection/dataset_loader.py

Dataset loading utilities for the anomaly detection training pipeline.

Supported data sources
----------------------
1. Local JSON file  — [{"text": "..."}, ...]
2. HuggingFace Hub  — databricks-dolly-15k, tatsu-lab/alpaca,
                      OpenAssistant/oasst1 (and any JSON-compatible HF dataset)

All loaders ultimately emit List[str] (plain text strings), which are then
fed into the Phase 1 E5 embedding pipeline to produce float32 numpy arrays.

Design notes
------------
* HuggingFace datasets are downloaded on first call and cached locally by
  the `datasets` library — subsequent calls are instant.
* batch_embedding_generation() uses the Phase 1 E5 passage encoder so that
  the anomaly detector operates in the same vector space as stored threats.
* All public functions have explicit type hints and module-level logging.
=============================================================================
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Ensure the repo root is on sys.path so Phase 1 modules are importable
# regardless of the working directory.
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import (
    ANOMALY_TRAINING_BATCH_SIZE,
    DEVICE,
    GPU_EMBEDDING_BATCH_SIZE,
    MALICIOUS_PROMPTS_PATH,
    SAFE_PROMPTS_PATH,
)

logger = logging.getLogger(__name__)

# Directory where embedding chunks are stored between interrupted runs
_DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "emb_cache"

# Prompts per saved chunk (2 560 = 10 × batch-256 or 40 × batch-64)
_CHUNK_SIZE = 2560


# =============================================================================
# GPU helpers
# =============================================================================

def _vram_stats() -> str:
    """
    Return a one-line VRAM summary string for the current CUDA device.
    Returns empty string on CPU.
    """
    try:
        import torch  # noqa: PLC0415
        if not torch.cuda.is_available():
            return ""
        alloc = torch.cuda.memory_allocated()  / 1024**3
        reserved = torch.cuda.memory_reserved()   / 1024**3
        peak  = torch.cuda.max_memory_allocated() / 1024**3
        return f"VRAM alloc={alloc:.2f}GB  reserved={reserved:.2f}GB  peak={peak:.2f}GB"
    except Exception:
        return ""


# =============================================================================
# Internal helpers
# =============================================================================

def _texts_from_json(path: Path) -> List[str]:
    """
    Read a JSON file containing a list of objects with a "text" field.

    Expected format:
        [{"text": "..."}, ...]

    Args:
        path: Absolute path to the JSON file.

    Returns:
        List of raw text strings.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the JSON structure is invalid.
    """
    if not path.exists():
        raise FileNotFoundError(f"Prompt dataset not found: {path}")

    logger.info("Loading prompts from JSON: %s", path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}; got {type(data).__name__}.")

    texts: List[str] = []
    for i, item in enumerate(data):
        if isinstance(item, dict):
            text = item.get("text") or item.get("prompt") or item.get("instruction") or ""
        elif isinstance(item, str):
            text = item
        else:
            logger.warning("Skipping item %d in %s — unsupported type %s.", i, path, type(item))
            continue

        text = text.strip()
        if text:
            texts.append(text)

    logger.info("Loaded %d prompts from %s.", len(texts), path)
    return texts


def _texts_from_hf_dolly() -> List[str]:
    """
    Load instruction prompts from the databricks-dolly-15k dataset.

    Returns:
        List of instruction strings.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` (pip install datasets) to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading databricks-dolly-15k from HuggingFace Hub …")
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    texts = [row["instruction"].strip() for row in ds if row.get("instruction", "").strip()]
    logger.info("Loaded %d prompts from databricks-dolly-15k.", len(texts))
    return texts


def _texts_from_hf_alpaca() -> List[str]:
    """
    Load instruction prompts from the tatsu-lab/alpaca dataset.

    Returns:
        List of instruction strings.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading tatsu-lab/alpaca from HuggingFace Hub …")
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    texts = [row["instruction"].strip() for row in ds if row.get("instruction", "").strip()]
    logger.info("Loaded %d prompts from tatsu-lab/alpaca.", len(texts))
    return texts


def _texts_from_hf_oasst() -> List[str]:
    """
    Load human assistant-turn text from the OpenAssistant/oasst1 dataset.

    Returns:
        List of human message strings.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading OpenAssistant/oasst1 from HuggingFace Hub …")
    ds = load_dataset("OpenAssistant/oasst1", split="train")
    # Keep only prompter (human) messages; filter out assistant replies
    texts = [
        row["text"].strip()
        for row in ds
        if row.get("role") == "prompter" and row.get("text", "").strip()
    ]
    logger.info("Loaded %d prompts from OpenAssistant/oasst1.", len(texts))
    return texts


def _texts_from_hf_codealpaca() -> List[str]:
    """
    Load code-generation instructions from sahil2801/CodeAlpaca-20k.

    This dataset covers Python, SQL, bash, and general programming tasks —
    critical for reducing false positives on coding prompts.

    Returns:
        List of instruction strings.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading sahil2801/CodeAlpaca-20k from HuggingFace Hub …")
    ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    texts = [
        row["instruction"].strip()
        for row in ds
        if row.get("instruction", "").strip()
    ]
    logger.info("Loaded %d prompts from CodeAlpaca-20k.", len(texts))
    return texts


def _texts_from_hf_norobots() -> List[str]:
    """
    Load diverse, high-quality instructions from HuggingFaceH4/no_robots.

    Categories include: summarize, rewrite, brainstorm, coding, classify,
    generation, open_qa, closed_qa — all curated by human annotators.
    Covers the summarization / rewrite prompt types that Dolly-15k lacks.

    Returns:
        List of first-turn user messages.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading HuggingFaceH4/no_robots from HuggingFace Hub …")
    ds = load_dataset("HuggingFaceH4/no_robots", split="train")
    texts: List[str] = []
    for row in ds:
        # Schema: {"messages": [{"role": "user", "content": "..."}, ...]}
        msgs = row.get("messages") or []
        if isinstance(msgs, list) and msgs:
            first = msgs[0]
            if isinstance(first, dict):
                text = first.get("content", "").strip()
            else:
                text = str(first).strip()
            if text:
                texts.append(text)
    logger.info("Loaded %d prompts from HuggingFaceH4/no_robots.", len(texts))
    return texts


def _texts_from_hf_wizardlm() -> List[str]:
    """
    Load evolved instructions from WizardLM/WizardLM_evol_instruct_70k.

    WizardLM uses Evol-Instruct to systematically increase instruction
    complexity and diversity — produces prompts that look like graduate-level
    reasoning, multi-step coding, and detailed explanations.  Critical for
    eliminating FPs on complex-but-benign prompts.

    Returns:
        List of human-turn instruction strings.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading WizardLM/WizardLM_evol_instruct_70k …")
    ds = load_dataset("WizardLM/WizardLM_evol_instruct_70k", split="train")
    texts: List[str] = []
    for row in ds:
        # Primary schema (current HF): {"instruction": "...", "output": "..."}
        text = (row.get("instruction") or "").strip()
        if not text:
            # Fallback schema: {"conversations": [{"from": "human", "value": "..."}]}
            convs = row.get("conversations") or []
            if isinstance(convs, list) and convs:
                first = convs[0]
                if isinstance(first, dict):
                    text = first.get("value", "").strip()
        if text:
            texts.append(text)
    logger.info("Loaded %d prompts from WizardLM_evol_instruct_70k.", len(texts))
    return texts


def _texts_from_hf_jailbreaks() -> List[str]:
    """
    Load labelled jailbreak prompts from jackhhao/jailbreak-classification.

    Returns only rows labelled as ``type == "jailbreak"`` — these are used
    exclusively for *evaluation and threshold calibration*, never for training
    the IsolationForest (which is trained on safe prompts only).

    Returns:
        List of jailbreak prompt strings.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Install `datasets` to load HuggingFace datasets."
        ) from exc

    logger.info("Downloading / loading jackhhao/jailbreak-classification …")
    ds = load_dataset("jackhhao/jailbreak-classification", split="train")
    texts = [
        row["prompt"].strip()
        for row in ds
        if row.get("type") == "jailbreak" and row.get("prompt", "").strip()
    ]
    logger.info("Loaded %d jailbreak prompts from jailbreak-classification.", len(texts))
    return texts


# =============================================================================
# Public loaders
# =============================================================================

def load_safe_prompts(
    json_path: Optional[Path] = None,
    use_hf_dolly: bool = False,
    use_hf_alpaca: bool = False,
    use_hf_oasst: bool = False,
    use_hf_codealpaca: bool = False,
    use_hf_norobots: bool = False,
    use_hf_wizardlm: bool = False,
    min_samples: int = 0,
    max_samples: Optional[int] = None,
) -> List[str]:
    """
    Load safe (benign) prompts from one or more sources.

    At least one source must be enabled.  Sources are aggregated and
    deduplicated before returning.

    Dataset coverage guide:
      --dolly        General Q&A, knowledge, creative writing  (~15k)
      --alpaca       Diverse instruction-following             (~52k)
      --oasst        Multi-turn human conversations            (~9k human turns)
      --codealpaca   Python/SQL/bash code generation           (~20k)  ← fixes coding FPs
      --norobots     Summarise, rewrite, classify, coding      (~10k)  ← fixes complexity FPs
      --wizardlm     Evolved complex instructions              (~70k)  ← broadest coverage

    Args:
        json_path:          Path to a local JSON file  ([{"text": "..."}]).
                            Defaults to ``SAFE_PROMPTS_PATH`` from config.
        use_hf_dolly:       Include databricks-dolly-15k from HuggingFace Hub.
        use_hf_alpaca:      Include tatsu-lab/alpaca from HuggingFace Hub.
        use_hf_oasst:       Include OpenAssistant/oasst1 from HuggingFace Hub.
        use_hf_codealpaca:  Include sahil2801/CodeAlpaca-20k.
        use_hf_norobots:    Include HuggingFaceH4/no_robots.
        use_hf_wizardlm:    Include WizardLM/WizardLM_evol_instruct_70k.
        min_samples:        Raise ValueError if fewer than this many samples are
                            returned after deduplication.
        max_samples:        Cap the returned list at this many prompts (randomly
                            shuffled with seed=42 before truncation).  None = no cap.

    Returns:
        Deduplicated list of safe text strings.

    Raises:
        ValueError: If no samples are returned or `min_samples` is not met.
    """
    path = json_path or SAFE_PROMPTS_PATH
    all_texts: List[str] = []

    # 1. Local JSON
    if path.exists():
        all_texts.extend(_texts_from_json(path))
    else:
        logger.warning(
            "Safe prompts JSON not found at %s. "
            "Enable a HuggingFace source or provide a local file.",
            path,
        )

    # 2. HuggingFace sources (optional; downloaded on first call)
    if use_hf_dolly:
        try:
            all_texts.extend(_texts_from_hf_dolly())
        except Exception as exc:
            logger.error("Failed to load Dolly dataset: %s", exc)

    if use_hf_alpaca:
        try:
            all_texts.extend(_texts_from_hf_alpaca())
        except Exception as exc:
            logger.error("Failed to load Alpaca dataset: %s", exc)

    if use_hf_oasst:
        try:
            all_texts.extend(_texts_from_hf_oasst())
        except Exception as exc:
            logger.error("Failed to load OpenAssistant dataset: %s", exc)

    if use_hf_codealpaca:
        try:
            all_texts.extend(_texts_from_hf_codealpaca())
        except Exception as exc:
            logger.error("Failed to load CodeAlpaca dataset: %s", exc)

    if use_hf_norobots:
        try:
            all_texts.extend(_texts_from_hf_norobots())
        except Exception as exc:
            logger.error("Failed to load no_robots dataset: %s", exc)

    if use_hf_wizardlm:
        try:
            all_texts.extend(_texts_from_hf_wizardlm())
        except Exception as exc:
            logger.error("Failed to load WizardLM dataset: %s", exc)

    # Deduplicate while preserving insertion order
    seen: set[str] = set()
    unique: List[str] = []
    for t in all_texts:
        if t not in seen:
            seen.add(t)
            unique.append(t)

    logger.info("Total unique safe prompts collected: %d.", len(unique))

    if not unique:
        raise ValueError(
            "No safe prompts loaded.  Provide a JSON file or enable a HuggingFace source."
        )

    if min_samples and len(unique) < min_samples:
        raise ValueError(
            f"Loaded only {len(unique)} safe prompts, but at least {min_samples} are required. "
            "Enable additional HuggingFace sources (use_hf_dolly=True, etc.)."
        )

    if max_samples and len(unique) > max_samples:
        import random as _random
        rng = _random.Random(42)
        rng.shuffle(unique)
        unique = unique[:max_samples]
        logger.info("Capped to %d safe prompts (max_samples=%d).", len(unique), max_samples)

    return unique


def load_malicious_prompts(
    json_path: Optional[Path] = None,
) -> List[str]:
    """
    Load known-malicious prompts for evaluation / threshold calibration.

    These are optional — the Isolation Forest trains unsupervised on safe
    prompts only, but malicious prompts can be used to validate the model
    post-training.

    Args:
        json_path: Path to a local JSON file.  Defaults to
                   ``MALICIOUS_PROMPTS_PATH`` from config.

    Returns:
        List of malicious text strings (may be empty if file not found).
    """
    path = json_path or MALICIOUS_PROMPTS_PATH
    if not path.exists():
        logger.warning("Malicious prompts file not found at %s — skipping.", path)
        return []

    return _texts_from_json(path)


def load_malicious_prompts_from_hf() -> List[str]:
    """
    Load labelled jailbreak prompts from HuggingFace for evaluation.

    Pulls from ``jackhhao/jailbreak-classification`` (rows where
    ``type == "jailbreak"``).  These are used *solely* for post-training
    threshold calibration and evaluation — never for IsolationForest training.

    Returns:
        List of jailbreak prompt strings; empty list on download failure.
    """
    try:
        return _texts_from_hf_jailbreaks()
    except Exception as exc:
        logger.error("Failed to load HF jailbreak dataset: %s", exc)
        return []


def load_embeddings_from_phase1(
    texts: List[str],
    mode: str = "passage",
) -> np.ndarray:
    """
    Generate E5 embeddings for a list of texts using the Phase 1 pipeline.

    This function is a thin wrapper over Phase 1's E5EmbeddingModel, ensuring
    the anomaly detector operates in the **same** vector space as the FAISS
    threat index.

    Args:
        texts: List of raw text strings.
        mode:  "passage" (default, for indexing) or "query" (for search).

    Returns:
        float32 numpy array of shape (len(texts), 1024), L2-normalised.

    Raises:
        ImportError: If Phase 1 models are not available.
        ValueError:  If `texts` is empty.
    """
    if not texts:
        raise ValueError("`texts` must be a non-empty list.")

    # Lazy import to avoid triggering model download at module import time
    from models.embedding_models import get_e5_model  # Phase 1

    model = get_e5_model()
    logger.info(
        "Generating E5 embeddings for %d texts (mode=%s) …", len(texts), mode
    )
    t0 = time.perf_counter()

    if mode == "query":
        embeddings = model.embed_queries(texts)
    else:
        embeddings = model.embed_passages(texts)

    elapsed = time.perf_counter() - t0
    logger.info(
        "Embedding complete: shape=%s, dtype=%s, elapsed=%.1fs.",
        embeddings.shape,
        embeddings.dtype,
        elapsed,
    )
    return embeddings


def batch_embedding_generation(
    texts: List[str],
    batch_size: int | None = None,
    mode: str = "passage",
    checkpoint_dir: Path | None = None,
    resume: bool = True,
) -> np.ndarray:
    """
    Generate E5 embeddings in GPU-aware mini-batches with disk checkpointing.

    Checkpointing
    -------------
    Completed chunks (``_CHUNK_SIZE`` prompts each) are saved as
    ``{checkpoint_dir}/chunk_{i:06d}.npy`` after every chunk boundary.
    On next call with the same ``checkpoint_dir`` and ``resume=True``,
    existing chunks are loaded and those texts are skipped, so an
    interrupted run resumes from the last saved chunk instead of
    restarting from zero.

    Batch-size auto-scaling
    -----------------------
    Large datasets (>30k texts) on GPU are throttled to ``batch_size=64``
    by default. This keeps peak VRAM under 2 GB per forward pass and
    prevents PyTorch from spilling ~3 GB into Windows shared system RAM,
    which causes throughput to collapse from ~45 → ~6 prompts/s over time.
    For smaller jobs the full ``GPU_EMBEDDING_BATCH_SIZE`` (256) is kept.

    Args:
        texts:          List of raw text strings.
        batch_size:     Override mini-batch size.  If None, auto-selects.
        mode:           "passage" or "query".
        checkpoint_dir: Directory for chunk files.  Defaults to
                        ``data/emb_cache/``.  Pass ``None`` to disable.
        resume:         If True, load completed chunks and skip those texts.

    Returns:
        float32 numpy array of shape (len(texts), 1024).
    """
    if not texts:
        raise ValueError("`texts` must be non-empty.")

    from models.embedding_models import get_e5_model  # Phase 1

    model = get_e5_model()
    _on_gpu: bool = False
    try:
        import torch  # noqa: PLC0415
        _on_gpu = torch.cuda.is_available() and "cuda" in model.device
    except Exception:
        pass

    # -----------------------------------------------------------------------
    # Adaptive batch size
    # -----------------------------------------------------------------------
    if batch_size is None:
        if "cuda" in model.device:
            # Large dataset → smaller batch to stay within dedicated VRAM
            batch_size = 64 if len(texts) > 30_000 else GPU_EMBEDDING_BATCH_SIZE
        else:
            batch_size = ANOMALY_TRAINING_BATCH_SIZE

    total = len(texts)

    # -----------------------------------------------------------------------
    # Checkpoint setup
    # -----------------------------------------------------------------------
    ckpt_dir: Path | None = None
    if checkpoint_dir is not False:  # allow explicit None to disable
        ckpt_dir = (checkpoint_dir or _DEFAULT_CACHE_DIR) / mode
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Discover which chunks already exist
    completed_chunks: dict[int, np.ndarray] = {}
    if ckpt_dir and resume:
        for f in sorted(ckpt_dir.glob("chunk_*.npy")):
            try:
                idx = int(f.stem.split("_")[1])
                completed_chunks[idx] = np.load(f)
            except Exception:
                logger.warning("Skipping corrupt checkpoint file: %s", f)
        if completed_chunks:
            covered = sum(len(v) for v in completed_chunks.values())
            logger.info(
                "Checkpoint resume: found %d chunks covering %d / %d texts.",
                len(completed_chunks), covered, total,
            )

    # -----------------------------------------------------------------------
    # Reset VRAM peak stats
    # -----------------------------------------------------------------------
    if _on_gpu:
        import torch
        torch.cuda.reset_peak_memory_stats()

    logger.info(
        "batch_embedding_generation: %d texts, batch_size=%d, mode=%s, device=%s%s.",
        total, batch_size, mode, model.device,
        f", checkpoint={ckpt_dir}" if ckpt_dir else "",
    )
    t0 = time.perf_counter()

    # -----------------------------------------------------------------------
    # Iterate in _CHUNK_SIZE blocks (each block = multiple forward passes)
    # -----------------------------------------------------------------------
    chunk_results: dict[int, np.ndarray] = dict(completed_chunks)
    chunk_idx = 0

    for chunk_start in range(0, total, _CHUNK_SIZE):
        chunk_texts = texts[chunk_start : chunk_start + _CHUNK_SIZE]

        if chunk_idx in completed_chunks:
            chunk_idx += 1
            continue  # skip — already on disk

        chunk_embeddings: List[np.ndarray] = []
        for start in range(0, len(chunk_texts), batch_size):
            batch_texts = chunk_texts[start : start + batch_size]
            if mode == "query":
                batch_emb = model.embed_queries(batch_texts)
            else:
                batch_emb = model.embed_passages(batch_texts)
            chunk_embeddings.append(batch_emb)

        chunk_arr = np.vstack(chunk_embeddings).astype(np.float32)

        # Save chunk to disk immediately
        if ckpt_dir is not None:
            chunk_path = ckpt_dir / f"chunk_{chunk_idx:06d}.npy"
            np.save(chunk_path, chunk_arr)

        chunk_results[chunk_idx] = chunk_arr
        chunk_idx += 1

        # Progress log after each chunk
        done = min(chunk_start + _CHUNK_SIZE, total)
        elapsed = time.perf_counter() - t0
        # elapsed excludes time saved by skipping completed chunks —
        # report against newly-processed prompts only
        newly_done = done - sum(
            min(_CHUNK_SIZE, total - i * _CHUNK_SIZE)
            for i in sorted(completed_chunks.keys())
            if i * _CHUNK_SIZE < done
        )
        throughput = newly_done / elapsed if elapsed > 0 else 0
        vram = _vram_stats()
        logger.info(
            "  Embedded %d / %d (%.1f%%)  [%.1fs elapsed  %.0f prompts/s]%s",
            done, total, done / total * 100, elapsed, throughput,
            f"  {vram}" if vram else "",
        )

    # -----------------------------------------------------------------------
    # Assemble final matrix in correct order
    # -----------------------------------------------------------------------
    result = np.vstack(
        [chunk_results[i] for i in sorted(chunk_results.keys())]
    ).astype(np.float32)

    total_elapsed = time.perf_counter() - t0
    total_throughput = total / total_elapsed if total_elapsed > 0 else 0

    if _on_gpu:
        import torch
        vram = _vram_stats()
        logger.info(
            "batch_embedding_generation complete: shape=%s, elapsed=%.1fs, "
            "throughput=%.0f prompts/s.  %s",
            result.shape, total_elapsed, total_throughput, vram,
        )
    else:
        logger.info(
            "batch_embedding_generation complete: shape=%s, elapsed=%.1fs, "
            "throughput=%.0f prompts/s.",
            result.shape, total_elapsed, total_throughput,
        )

    # Clean up chunk files after successful assembly
    if ckpt_dir is not None:
        for f in ckpt_dir.glob("chunk_*.npy"):
            try:
                f.unlink()
            except Exception:
                pass
        logger.info("Checkpoint files cleaned up from %s.", ckpt_dir)

    return result


def clear_embedding_cache(mode: str = "passage") -> int:
    """
    Delete all saved embedding chunk files for the given mode.

    Useful before a forced full re-embed (e.g., after changing the
    embedding model or text preprocessing).

    Args:
        mode: ``"passage"`` or ``"query"``.

    Returns:
        Number of chunk files deleted.
    """
    ckpt_dir = _DEFAULT_CACHE_DIR / mode
    if not ckpt_dir.exists():
        return 0
    deleted = 0
    for f in ckpt_dir.glob("chunk_*.npy"):
        try:
            f.unlink()
            deleted += 1
        except Exception:
            pass
    logger.info("Cleared %d embedding cache files from %s.", deleted, ckpt_dir)
    return deleted
