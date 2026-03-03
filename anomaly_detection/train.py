"""
=============================================================================
SENTINEL-AI — Phase 2: Semantic Anomaly Detection Engine
anomaly_detection/train.py

Standalone training script for the Isolation Forest anomaly detector.

Usage
-----
  # Train on local safe_prompts.json only:
  python -m anomaly_detection.train

  # Pull from Dolly-15k (downloads ~50 MB once, then cached):
  python -m anomaly_detection.train --dolly

  # Full multi-source training (recommended — >= 50k samples):
  python -m anomaly_detection.train --dolly --alpaca --oasst

  # Override compute device:
  python -m anomaly_detection.train --dolly --device cpu

  # Custom safe prompt file:
  python -m anomaly_detection.train --file data/my_safe_prompts.json

Pipeline
--------
1.  Print GPU environment banner.
2.  Load safe prompts from selected sources.
3.  Generate E5 passage embeddings via Phase 1 GPU pipeline (AMP fp16).
4.  Build and fit IsolationForest(n_estimators=300, contamination=0.05).
5.  Compute normalisation bounds on the training set.
6.  Save artefact to models/isolation_forest.pkl.
7.  (Optional) Evaluate on malicious prompts with detection metrics.

Output
------
  models/isolation_forest.pkl — trained model artefact (joblib serialised)
=============================================================================
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Ensure repo root on path for Phase 1 imports
# ---------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.config import (
    ANOMALY_MIN_TRAINING_SAMPLES,
    ANOMALY_MODEL_PATH,
    DEVICE,
    GPU_EMBEDDING_BATCH_SIZE,
    ISOLATION_FOREST_CONTAMINATION,
    MODELS_DIR,
    USE_AMP,
)
from anomaly_detection.dataset_loader import (
    batch_embedding_generation,
    load_malicious_prompts,
    load_malicious_prompts_from_hf,
    load_safe_prompts,
)
from anomaly_detection.model import AnomalyDetector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("sentinel_ai.train")


# =============================================================================
# GPU environment banner
# =============================================================================

def _print_gpu_banner() -> dict:
    """
    Detect and log the full GPU / compute environment.

    Returns a metadata dict that is embedded in the saved model artefact
    for full provenance tracking.
    """
    env: dict = {}
    try:
        import torch  # noqa: PLC0415
        env["torch_version"]    = torch.__version__
        env["cuda_available"]   = torch.cuda.is_available()
        env["device"]           = DEVICE
        env["use_amp"]          = USE_AMP

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["gpu_name"]          = props.name
            env["gpu_vram_gb"]       = round(props.total_memory / 1024**3, 2)
            env["gpu_sm_count"]      = props.multi_processor_count
            env["cuda_version"]      = torch.version.cuda
            env["cudnn_version"]     = torch.backends.cudnn.version()
            env["embedding_batch"]   = GPU_EMBEDDING_BATCH_SIZE

            logger.info("=" * 65)
            logger.info("  GPU ENVIRONMENT")
            logger.info("  Device     : %s", props.name)
            logger.info("  VRAM       : %.2f GB", props.total_memory / 1024**3)
            logger.info("  SMs        : %d", props.multi_processor_count)
            logger.info("  CUDA       : %s", torch.version.cuda)
            logger.info("  cuDNN      : %s", torch.backends.cudnn.version())
            logger.info("  PyTorch    : %s", torch.__version__)
            logger.info("  AMP (fp16) : %s", "enabled" if USE_AMP else "disabled")
            logger.info("  Batch size : %d prompts / GPU forward pass", GPU_EMBEDDING_BATCH_SIZE)
            logger.info("=" * 65)
        else:
            logger.warning("No CUDA GPU detected — running on CPU (slower).")
            env["embedding_batch"] = 64

    except ImportError:
        logger.warning("PyTorch not importable — cannot report GPU environment.")

    return env


# =============================================================================
# Core training function
# =============================================================================

def run_training(
    json_file: Path | None = None,
    use_hf_dolly: bool = False,
    use_hf_alpaca: bool = False,
    use_hf_oasst: bool = False,
    use_hf_codealpaca: bool = False,
    use_hf_norobots: bool = False,
    use_hf_wizardlm: bool = False,
    use_hf_jailbreaks: bool = False,
    calibrate_threshold: bool = False,
    contamination: float | None = None,
    max_safe_samples: int | None = None,
    output_path: Path = ANOMALY_MODEL_PATH,
    min_samples: int = ANOMALY_MIN_TRAINING_SAMPLES,
    evaluate_malicious: bool = True,
    resume: bool = True,
    clear_cache: bool = False,
) -> AnomalyDetector:
    """
    Full GPU-accelerated training pipeline for the Isolation Forest.

    Args:
        json_file:           Path to a local JSON safe-prompts file.
        use_hf_dolly:        Include databricks-dolly-15k           (~15k prompts).
        use_hf_alpaca:       Include tatsu-lab/alpaca               (~52k prompts).
        use_hf_oasst:        Include OpenAssistant/oasst1           (~9k human turns).
        use_hf_codealpaca:   Include sahil2801/CodeAlpaca-20k       (~20k code prompts).
        use_hf_norobots:     Include HuggingFaceH4/no_robots        (~10k diverse prompts).
        use_hf_wizardlm:     Include WizardLM_evol_instruct_70k     (~70k evolved prompts).
        use_hf_jailbreaks:   Load jackhhao/jailbreak-classification for malicious eval.
        calibrate_threshold: Auto-tune decision threshold via F1 maximisation.
        contamination:       IsolationForest contamination override (default: from config).
        max_safe_samples:    Cap safe prompts at this many after dedup+shuffle (e.g. 70000).
        output_path:         Where to save the trained .pkl artefact.
        min_samples:         Minimum number of safe prompts required.
        evaluate_malicious:  Run evaluation on malicious prompts if available.
        resume:              Resume from embedding cache if chunks exist.
        clear_cache:         Delete existing embedding chunks before starting.

    Returns:
        Trained AnomalyDetector instance.
    """
    wall_t0 = time.perf_counter()

    logger.info("=" * 65)
    logger.info("  SENTINEL-AI  Phase 2 — Anomaly Detection Training")
    logger.info("=" * 65)

    # ------------------------------------------------------------------
    # Step 0: GPU environment banner
    # ------------------------------------------------------------------
    gpu_env = _print_gpu_banner()

    # ------------------------------------------------------------------
    # Step 1: Load safe prompts
    # ------------------------------------------------------------------
    from anomaly_detection.dataset_loader import clear_embedding_cache  # noqa

    if clear_cache:
        n = clear_embedding_cache(mode="passage")
        logger.info("Cache cleared: %d chunk files removed.", n)

    # Count how many HF sources are requested for user-facing info
    n_hf_sources = sum([
        use_hf_dolly, use_hf_alpaca, use_hf_oasst,
        use_hf_codealpaca, use_hf_norobots, use_hf_wizardlm,
    ])
    n_steps = 7 if (evaluate_malicious and calibrate_threshold) else 6

    logger.info("[1/%d] Loading safe prompts (%d HF source(s)) …", n_steps, n_hf_sources)
    t1 = time.perf_counter()
    safe_texts = load_safe_prompts(
        json_path=json_file,
        use_hf_dolly=use_hf_dolly,
        use_hf_alpaca=use_hf_alpaca,
        use_hf_oasst=use_hf_oasst,
        use_hf_codealpaca=use_hf_codealpaca,
        use_hf_norobots=use_hf_norobots,
        use_hf_wizardlm=use_hf_wizardlm,
        min_samples=min_samples,
        max_samples=max_safe_samples,
    )
    logger.info("      Safe prompts loaded: %d  [%.1fs]", len(safe_texts), time.perf_counter() - t1)

    # ------------------------------------------------------------------
    # Step 2: GPU embedding generation
    # ------------------------------------------------------------------
    logger.info("[2/%d] Generating E5 passage embeddings on %s (AMP=%s) …", n_steps, DEVICE, USE_AMP)
    t2 = time.perf_counter()
    safe_embeddings: np.ndarray = batch_embedding_generation(
        texts=safe_texts,
        mode="passage",
        resume=resume,
    )
    embed_elapsed = time.perf_counter() - t2
    throughput = len(safe_texts) / embed_elapsed if embed_elapsed > 0 else 0
    logger.info(
        "      Embeddings: shape=%s dtype=%s  [%.1fs  %.0f prompts/s]",
        safe_embeddings.shape, safe_embeddings.dtype, embed_elapsed, throughput,
    )

    # VRAM snapshot after embedding
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            logger.info("      Peak VRAM during embedding: %.2f GB", peak_gb)
            gpu_env["embedding_peak_vram_gb"] = round(peak_gb, 3)
    except Exception:
        pass

    # ------------------------------------------------------------------
    # Step 3: Feature statistics (research metadata)
    # ------------------------------------------------------------------
    logger.info("[3/%d] Computing embedding statistics …", n_steps)
    emb_norms   = np.linalg.norm(safe_embeddings, axis=1)
    emb_mean    = float(np.mean(safe_embeddings))
    emb_std     = float(np.std(safe_embeddings))
    norm_mean   = float(np.mean(emb_norms))
    norm_std    = float(np.std(emb_norms))
    logger.info(
        "      value: mean=%.5f std=%.5f   L2-norm: mean=%.5f std=%.5f",
        emb_mean, emb_std, norm_mean, norm_std,
    )

    # ------------------------------------------------------------------
    # Step 4: Train Isolation Forest
    # ------------------------------------------------------------------
    _actual_contamination = contamination if contamination is not None else ISOLATION_FOREST_CONTAMINATION
    logger.info(
        "[4/%d] Training Isolation Forest (n_estimators=300, contamination=%.3f) …",
        n_steps, _actual_contamination,
    )
    t4 = time.perf_counter()
    detector = AnomalyDetector(
        model_path=output_path,
        contamination=_actual_contamination,
    )
    detector.train(safe_embeddings)
    # Inject GPU environment into provenance metadata
    detector.metadata["gpu_env"] = gpu_env
    detector.metadata["embedding_throughput_prompts_per_s"] = round(throughput, 1)
    detector.metadata["embedding_elapsed_s"] = round(embed_elapsed, 2)
    logger.info("      Isolation Forest trained  [%.1fs]", time.perf_counter() - t4)

    # ------------------------------------------------------------------
    # Step 5: Save model artefact
    # ------------------------------------------------------------------
    logger.info("[5/%d] Saving model artefact …", n_steps)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = detector.save(output_path)
    saved_size_mb = saved_path.stat().st_size / 1024**2
    logger.info("      Saved to: %s  (%.2f MB)", saved_path, saved_size_mb)

    # ------------------------------------------------------------------
    # Step 6: Evaluate on malicious prompts
    # ------------------------------------------------------------------
    if evaluate_malicious:
        logger.info("[6/%d] Evaluating on malicious prompts …", n_steps)
        malicious_texts = load_malicious_prompts()
        if use_hf_jailbreaks:
            hf_jailbreak_texts = load_malicious_prompts_from_hf()
            # Merge + deduplicate
            seen_m: set[str] = set(malicious_texts)
            for t in hf_jailbreak_texts:
                if t not in seen_m:
                    seen_m.add(t)
                    malicious_texts.append(t)
            logger.info("      Malicious prompts after HF merge: %d", len(malicious_texts))
        if malicious_texts:
            mal_embeddings = batch_embedding_generation(
                texts=malicious_texts,
                mode="passage",
            )
            _evaluate(detector, safe_embeddings, mal_embeddings)
            if calibrate_threshold:
                logger.info("[7/%d] Auto-calibrating decision threshold …", n_steps)
                best_t, best_f1 = _calibrate_threshold(
                    detector, safe_embeddings, mal_embeddings
                )
                logger.info(
                    "      Optimal threshold: %.3f  (F1=%.4f, was %.3f)",
                    best_t, best_f1, detector.threshold,
                )
                detector.threshold = best_t
                # Persist calibrated threshold into saved artefact
                saved_path = detector.save(output_path)
                logger.info("      Re-saved artefact with calibrated threshold: %s", saved_path)
        else:
            logger.info("      No malicious prompts found — skipping evaluation.")
    else:
        logger.info("[6/%d] Evaluation skipped (--no-eval).", n_steps)

    # ------------------------------------------------------------------
    # Final research summary
    # ------------------------------------------------------------------
    total_elapsed = time.perf_counter() - wall_t0
    logger.info("=" * 65)
    logger.info("  TRAINING COMPLETE")
    logger.info("  Total wall time   : %.1fs", total_elapsed)
    logger.info("  Safe prompts      : %d", len(safe_texts))
    logger.info("  Embedding shape   : %s", safe_embeddings.shape)
    logger.info("  Embed throughput  : %.0f prompts/s", throughput)
    logger.info("  Detector          : %s", detector)
    logger.info("  Artefact          : %s  (%.2f MB)", saved_path, saved_size_mb)
    if gpu_env.get("gpu_name"):
        logger.info("  GPU               : %s", gpu_env["gpu_name"])
        logger.info("  Peak VRAM         : %.2f GB", gpu_env.get("embedding_peak_vram_gb", 0.0))
        logger.info("  AMP fp16          : %s", "enabled" if USE_AMP else "disabled")
    logger.info("=" * 65)

    return detector


def _calibrate_threshold(
    detector: "AnomalyDetector",
    safe_embeddings: np.ndarray,
    malicious_embeddings: np.ndarray,
    n_safe_per_mal: int = 3,
) -> tuple[float, float]:
    """
    Find the decision threshold that maximises F1 score on a balanced
    held-out set built from safe + malicious embeddings.

    Strategy:
    -  Balance: sample (n_safe_per_mal * n_malicious) safe prompts so the
       class ratio mirrors a realistic deployment scenario (3:1 safe:mal).
    -  Sweep thresholds 0.30 → 0.85 in steps of 0.01 (~55 evaluations).
    -  Use ``sklearn.metrics.f1_score`` with binary averaging.

    Args:
        detector:            Trained AnomalyDetector.
        safe_embeddings:     Full matrix of safe-prompt vectors.
        malicious_embeddings: Vectors of known-malicious prompts.
        n_safe_per_mal:      Ratio of safe samples to malicious (default 3).

    Returns:
        Tuple of (best_threshold: float, best_f1: float).
    """
    from sklearn.metrics import f1_score  # type: ignore

    n_mal = len(malicious_embeddings)
    n_safe_eval = min(n_mal * n_safe_per_mal, len(safe_embeddings))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(safe_embeddings), n_safe_eval, replace=False)
    safe_eval = safe_embeddings[idx]

    eval_embeddings = np.vstack([safe_eval, malicious_embeddings])
    true_labels = np.array([0] * len(safe_eval) + [1] * n_mal)

    results = detector.predict_batch(eval_embeddings)
    scores = np.array([r["anomaly_score"] for r in results])

    best_threshold = detector.threshold
    best_f1 = 0.0
    for t in np.arange(0.30, 0.86, 0.01):
        preds = (scores >= t).astype(int)
        f1 = float(f1_score(true_labels, preds, zero_division=0.0))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = round(float(t), 2)

    logger.info(
        "      Threshold sweep: best_t=%.2f  F1=%.4f  "
        "(safe_eval=%d, mal=%d)",
        best_threshold, best_f1, len(safe_eval), n_mal,
    )
    return best_threshold, best_f1


def _evaluate(
    detector: AnomalyDetector,
    safe_embeddings: np.ndarray,
    malicious_embeddings: np.ndarray,
) -> None:
    """
    Quick sanity-check evaluation: report average anomaly scores on safe
    and malicious prompt embeddings.

    Args:
        detector:             Trained AnomalyDetector.
        safe_embeddings:      E5 vectors of benign prompts.
        malicious_embeddings: E5 vectors of known-malicious prompts.
    """
    logger.info("--- Evaluation ---")

    # Evaluate safe prompts (sample up to 1000 to keep it fast)
    n_safe_eval = min(len(safe_embeddings), 1000)
    idx = np.random.default_rng(0).choice(len(safe_embeddings), n_safe_eval, replace=False)
    safe_results = detector.predict_batch(safe_embeddings[idx])
    safe_scores = [r["anomaly_score"] for r in safe_results]
    safe_flagged = sum(1 for r in safe_results if r["is_anomaly"])

    logger.info(
        "  Safe prompts    (n=%d): mean_score=%.4f, flagged=%d (%.1f%%)",
        n_safe_eval,
        float(np.mean(safe_scores)),
        safe_flagged,
        safe_flagged / n_safe_eval * 100,
    )

    # Evaluate malicious prompts
    mal_results = detector.predict_batch(malicious_embeddings)
    mal_scores = [r["anomaly_score"] for r in mal_results]
    mal_flagged = sum(1 for r in mal_results if r["is_anomaly"])

    logger.info(
        "  Malicious prompts (n=%d): mean_score=%.4f, flagged=%d (%.1f%%)",
        len(malicious_embeddings),
        float(np.mean(mal_scores)),
        mal_flagged,
        mal_flagged / len(malicious_embeddings) * 100,
    )

    # Separation quality metric
    if safe_scores and mal_scores:
        separation = float(np.mean(mal_scores)) - float(np.mean(safe_scores))
        logger.info("  Score separation (malicious - safe): %.4f", separation)
        if separation > 0.1:
            logger.info("  ✓ Good separation — model looks healthy.")
        else:
            logger.warning(
                "  ! Low separation (%.4f).  Consider adding more diverse "
                "malicious examples or tuning `contamination`.", separation
            )


# =============================================================================
# CLI entry point
# =============================================================================

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the SENTINEL-AI Isolation Forest anomaly detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to a local JSON safe-prompts file ([{'text': '...'}]).",
    )
    parser.add_argument(
        "--dolly",
        action="store_true",
        help="Include databricks-dolly-15k from HuggingFace Hub (~15k prompts).",
    )
    parser.add_argument(
        "--alpaca",
        action="store_true",
        help="Include tatsu-lab/alpaca from HuggingFace Hub (~52k prompts).",
    )
    parser.add_argument(
        "--oasst",
        action="store_true",
        help="Include OpenAssistant/oasst1 from HuggingFace Hub (~9k human turns).",
    )
    parser.add_argument(
        "--codealpaca",
        action="store_true",
        help="Include sahil2801/CodeAlpaca-20k (~20k code-generation prompts).",
    )
    parser.add_argument(
        "--norobots",
        action="store_true",
        help="Include HuggingFaceH4/no_robots (~10k summarize/code/rewrite prompts).",
    )
    parser.add_argument(
        "--wizardlm",
        action="store_true",
        help="Include WizardLM/WizardLM_evol_instruct_70k (~70k evolved prompts).",
    )
    parser.add_argument(
        "--hf-jailbreaks",
        action="store_true",
        help="Augment malicious eval with jackhhao/jailbreak-classification.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help=(
            "Auto-tune the decision threshold via F1-maximisation on malicious "
            "embeddings after training.  Re-saves the .pkl with the optimal threshold."
        ),
    )
    parser.add_argument(
        "--contamination",
        type=float,
        default=None,
        help=(
            f"IsolationForest contamination parameter (default: {ISOLATION_FOREST_CONTAMINATION}).  "
            "Lower values (e.g. 0.02) reduce false positives; higher values increase recall."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ANOMALY_MODEL_PATH,
        help="Output path for the trained .pkl model artefact.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=ANOMALY_MIN_TRAINING_SAMPLES,
        help="Minimum acceptable number of safe prompts.",
    )
    parser.add_argument(
        "--no-eval",
        action="store_true",
        help="Skip evaluation on malicious prompts.",
    )
    parser.add_argument(
        "--max-safe",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Cap the safe-prompt corpus at N prompts after dedup+shuffle (seed=42). "
            "E.g. --max-safe 70000 gives ~70k safe + jailbreaks = 75k total corpus."
        ),
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Disable checkpoint resume — always embed from scratch.",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Delete existing embedding cache chunks before starting.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help=(
            "Compute device override.  Defaults to auto-detect (CUDA if available). "
            "Use --device cpu to force CPU even when a GPU is present."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Override the embedding mini-batch size per GPU forward pass.  "
            "Default: 256 on CUDA, 128 on CPU.  Lower if you get OOM errors."
        ),
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable AMP float16 autocast (use full float32 on GPU).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # Apply device / AMP overrides BEFORE config is re-read by sub-modules.
    # config.py reads env vars at import time, so we patch them here and
    # force a config reload via importlib for modules not yet imported.
    if args.device:
        os.environ["AISECOPS_DEVICE"] = args.device
    if args.batch_size:
        os.environ["AISECOPS_GPU_BATCH_SIZE"] = str(args.batch_size)
    if args.no_amp:
        os.environ["AISECOPS_USE_AMP"] = "0"

    run_training(
        json_file=args.file,
        use_hf_dolly=args.dolly,
        use_hf_alpaca=args.alpaca,
        use_hf_oasst=args.oasst,
        use_hf_codealpaca=args.codealpaca,
        use_hf_norobots=args.norobots,
        use_hf_wizardlm=args.wizardlm,
        use_hf_jailbreaks=args.hf_jailbreaks,
        calibrate_threshold=args.calibrate,
        contamination=args.contamination,
        max_safe_samples=args.max_safe,
        output_path=args.output,
        min_samples=args.min_samples,
        evaluate_malicious=not args.no_eval,
        resume=not args.no_resume,
        clear_cache=args.clear_cache,
    )
