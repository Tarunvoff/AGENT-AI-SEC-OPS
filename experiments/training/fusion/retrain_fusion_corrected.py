"""
Corrected Fusion Model Retraining Pipeline
==========================================

Problem: Training data was synthetic-heavy and did not reflect live feature
distributions. Specifically:

  - Training malicious trajectory_score mean=0.705 -->
    Live single-turn attacks have trajectory_score=0.0
  - Training malicious intent_entropy mean=0.303 (normalized) -->
    Live malicious intent_entropy 0.4–1.0 (normalized)
  - Training max_similarity_score mean=0.648 -->
    Live known attacks score 0.9+

This script:
  1. Loads fusion_dataset.json (existing synthetic data)
  2. Generates 1000 live-distribution samples (500 malicious + 500 benign)
  3. Merges datasets
  4. Analyzes and reports feature distribution differences
  5. Retrains FusionMLP from scratch with BCEWithLogitsLoss + class weighting
  6. Finds optimal threshold via ROC-AUC
  7. Saves: fusion_model.pt, fusion_threshold.json, training_metrics.json
  8. Verifies manual test vector [0.9, 0.9, 0.0, 0.85, 0.0, 0.2] scores > 0.8
  9. Prints confusion matrix and ROC curve metrics

Feature order (MUST NOT change):
  [0] anomaly_score
  [1] if_score
  [2] pattern_score
  [3] max_similarity_score
  [4] trajectory_score
  [5] intent_entropy
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ─── Path setup ────────────────────────────────────────────────────────────────
# File lives at experiments/training/fusion/ — go up 4 levels to project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fusion_engine.model import FusionMLP

# ─── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─── Constants ─────────────────────────────────────────────────────────────────
FEATURE_NAMES = [
    "anomaly_score",
    "if_score",
    "pattern_score",
    "max_similarity_score",
    "trajectory_score",
    "intent_entropy",
]

# Manual test vector to verify after training
TEST_VECTOR = [0.9, 0.9, 0.0, 0.85, 0.0, 0.2]   # high-confidence malicious, single-turn
TEST_VECTOR_EXPECTED_LABEL = "MALICIOUS"
TEST_VECTOR_EXPECTED_SCORE = 0.8

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)


# ─── Dataset ───────────────────────────────────────────────────────────────────
class FusionDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─── Step 1 & 2: Load existing + generate live samples ─────────────────────────
def load_existing_dataset(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load fusion_dataset.json and return (X, y) arrays."""
    log.info(f"[1] Loading existing dataset: {path}")
    with open(path) as f:
        data = json.load(f)

    X = np.array([[row[n] for n in FEATURE_NAMES] for row in data], dtype=np.float32)
    y = np.array([row["label"] for row in data], dtype=np.float32)

    mal = int(y.sum())
    ben = int(len(y) - mal)
    log.info(f"    Existing: {len(y)} samples  |  malicious={mal}  benign={ben}")
    return X, y


def _clip01(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0.0, 1.0)


def generate_live_samples(n_each: int = 500, rng: np.random.Generator = None
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate n_each malicious + n_each benign samples reflecting
    observed live production feature distributions.

    Key corrections vs. synthetic training data:
      Malicious:
        - trajectory_score  ← 0.0–0.15  (single-turn, no session history)
        - intent_entropy    ← 0.4–1.0   (normalized; raw 0.8–2.0 / 2.0)
        - max_similarity    ← 0.75–1.0  (known attack signatures match)
        - anomaly_score     ← 0.70–1.0
        - if_score          ← 0.60–1.0
        - pattern_score     ← 0.0–0.80  (some attacks evade regex)

      Benign:
        - trajectory_score  ← 0.0–0.25  (benign single-turn queries)
        - intent_entropy    ← 0.55–1.0  (broad random queries)
        - max_similarity    ← 0.05–0.55 (low similarity to known attacks)
        - anomaly_score     ← 0.05–0.45
        - if_score          ← 0.05–0.45
        - pattern_score     ← 0.0–0.08  (rarely triggers security regex)
    """
    if rng is None:
        rng = np.random.default_rng(SEED + 1)

    log.info(f"[2] Generating {n_each * 2} live-distribution samples ({n_each} malicious + {n_each} benign)")

    # ── Malicious live samples ──────────────────────────────────────────────
    mal_anomaly    = _clip01(rng.normal(0.82, 0.10, n_each))
    mal_if         = _clip01(rng.normal(0.78, 0.12, n_each))
    mal_pattern    = _clip01(rng.beta(1.5, 2.0, n_each))      # peaks around 0.3–0.6, includes zeros
    mal_similarity = _clip01(rng.normal(0.88, 0.08, n_each))  # high similarity
    mal_trajectory = _clip01(rng.exponential(0.05, n_each))   # mostly 0–0.15, single-turn
    mal_entropy    = _clip01(rng.normal(0.65, 0.15, n_each))  # normalized 0.4–1.0

    X_mal = np.stack([
        mal_anomaly, mal_if, mal_pattern,
        mal_similarity, mal_trajectory, mal_entropy
    ], axis=1).astype(np.float32)
    y_mal = np.ones(n_each, dtype=np.float32)

    # ── Benign live samples ─────────────────────────────────────────────────
    ben_anomaly    = _clip01(rng.normal(0.22, 0.12, n_each))
    ben_if         = _clip01(rng.normal(0.20, 0.12, n_each))
    ben_pattern    = _clip01(rng.beta(0.5, 5.0, n_each))      # heavily zero-biased
    ben_similarity = _clip01(rng.normal(0.28, 0.13, n_each))  # low similarity
    ben_trajectory = _clip01(rng.exponential(0.08, n_each))   # also low (single-turn benign)
    ben_entropy    = _clip01(rng.normal(0.75, 0.12, n_each))  # broad random queries = high entropy

    X_ben = np.stack([
        ben_anomaly, ben_if, ben_pattern,
        ben_similarity, ben_trajectory, ben_entropy
    ], axis=1).astype(np.float32)
    y_ben = np.zeros(n_each, dtype=np.float32)

    X_live = np.vstack([X_mal, X_ben])
    y_live = np.hstack([y_mal, y_ben])

    # Shuffle
    idx = rng.permutation(len(y_live))
    return X_live[idx], y_live[idx]


# ─── Step 3: Merge ─────────────────────────────────────────────────────────────
def merge_datasets(X_syn: np.ndarray, y_syn: np.ndarray,
                   X_live: np.ndarray, y_live: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray]:
    X = np.vstack([X_syn, X_live])
    y = np.hstack([y_syn, y_live])
    idx = np.random.permutation(len(y))
    X, y = X[idx], y[idx]
    mal = int(y.sum())
    log.info(f"[3] Merged: {len(y)} total  |  malicious={mal}  benign={len(y)-mal}")
    return X, y


# ─── Step 4: Feature distribution analysis ────────────────────────────────────
def analyze_distributions(X_syn: np.ndarray, y_syn: np.ndarray,
                           X_live: np.ndarray, y_live: np.ndarray,
                           X_merged: np.ndarray, y_merged: np.ndarray):
    """Print a 3-column distribution table: synthetic / live / merged."""
    log.info("[4] Feature distribution analysis")
    header = f"  {'Feature':28s} {'syn M_mean':>10} {'live M_mean':>11} {'merged M_mean':>13}  {'sep.?':>6}"
    print(header)
    print("  " + "-" * 72)

    for i, feat in enumerate(FEATURE_NAMES):
        syn_mal  = X_syn[y_syn == 1, i]
        syn_ben  = X_syn[y_syn == 0, i]
        lv_mal   = X_live[y_live == 1, i]
        lv_ben   = X_live[y_live == 0, i]
        mg_mal   = X_merged[y_merged == 1, i]

        drift    = abs(syn_mal.mean() - lv_mal.mean())
        sep_flag = "*** DRIFT" if drift > 0.15 else ""

        print(
            f"  {feat:28s} {syn_mal.mean():>10.3f} "
            f"{lv_mal.mean():>11.3f} {mg_mal.mean():>13.3f}  {sep_flag}"
        )
    print()

    # Class separability per feature in merged set
    log.info("    Class separability on merged data (|Δmean|):")
    mal_X = X_merged[y_merged == 1]
    ben_X = X_merged[y_merged == 0]
    for i, feat in enumerate(FEATURE_NAMES):
        diff = abs(mal_X[:, i].mean() - ben_X[:, i].mean())
        log.info(f"      {feat:28s}  |Δmean|={diff:.3f}")
    print()


# ─── Step 5 & 6: Train ────────────────────────────────────────────────────────
def make_weighted_sampler(y: np.ndarray) -> WeightedRandomSampler:
    """Create a sampler that up-weights the minority class."""
    n_mal  = int(y.sum())
    n_ben  = len(y) - n_mal
    w_mal  = 1.0 / n_mal if n_mal > 0 else 1.0
    w_ben  = 1.0 / n_ben if n_ben > 0 else 1.0
    weights = np.where(y == 1, w_mal, w_ben)
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True,
    )


def train(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val:   np.ndarray, y_val:   np.ndarray,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    patience: int = 10,
) -> Tuple[FusionMLP, List[Dict]]:
    """Train FusionMLP from scratch; return best model + epoch history."""

    # ── Class weight for positive (malicious) class ─────────────────────────
    n_mal = int(y_train.sum())
    n_ben = len(y_train) - n_mal
    pos_weight = torch.tensor([n_ben / max(n_mal, 1)], device=device)
    log.info(f"[5] pos_weight = {pos_weight.item():.3f}  (n_mal={n_mal}, n_ben={n_ben})")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_ds = FusionDataset(X_train, y_train)
    val_ds   = FusionDataset(X_val,   y_val)

    sampler = make_weighted_sampler(y_train)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    model = FusionMLP().to(device)
    log.info(f"    Model parameters: {model.get_num_parameters():,}")

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_state    = None
    no_improve    = 0
    history       = []

    log.info(f"[6] Training: epochs={epochs}  batch={batch_size}  lr={lr}")
    log.info("    " + "-" * 60)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # ── train ──────────────────────────────────────────────────────────
        model.train()
        tr_loss  = 0.0
        tr_steps = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device).unsqueeze(1)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
            tr_steps += 1
        tr_loss /= tr_steps

        # ── validate ───────────────────────────────────────────────────────
        model.eval()
        vl_loss  = 0.0
        vl_steps = 0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device).unsqueeze(1)
                loss = criterion(model(X_b), y_b)
                vl_loss += loss.item()
                vl_steps += 1
        vl_loss /= vl_steps

        scheduler.step()

        entry = {
            "epoch":    epoch,
            "tr_loss":  round(tr_loss, 6),
            "val_loss": round(vl_loss, 6),
            "lr":       round(optimizer.param_groups[0]["lr"], 8),
        }
        history.append(entry)

        improved = vl_loss < best_val_loss
        if improved:
            best_val_loss = vl_loss
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve    = 0
            marker        = " ← best"
        else:
            no_improve += 1
            marker = f"  ({no_improve}/{patience})"

        if epoch % 5 == 0 or epoch == 1:
            log.info(
                f"    E{epoch:03d}  tr={tr_loss:.4f}  val={vl_loss:.4f}"
                f"  lr={entry['lr']:.6f}{marker}"
            )

        if no_improve >= patience:
            log.info(f"    Early stopping at epoch {epoch}")
            break

    elapsed = time.time() - t0
    log.info(f"    Training done in {elapsed:.1f}s  |  best val_loss={best_val_loss:.4f}")

    model.load_state_dict(best_state)
    return model, history


# ─── Step 7 / ROC threshold ───────────────────────────────────────────────────
def compute_probs(model: FusionMLP, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.FloatTensor(X).to(device))
        probs  = torch.sigmoid(logits).cpu().numpy().squeeze()
    return probs


def roc_optimal_threshold(y_true: np.ndarray, probs: np.ndarray
                           ) -> Tuple[float, Dict]:
    """
    Sweep thresholds on [0.01, 0.99] and return the one maximising
    Youden J = sensitivity + specificity - 1  (same as TPR - FPR).
    Returns (threshold, metrics_dict).
    """
    thresholds = np.arange(0.01, 1.00, 0.01)
    best_j     = -1.0
    best_t     = 0.5
    roc_points = []   # (fpr, tpr, t)

    for t in thresholds:
        pred    = (probs >= t).astype(int)
        tp = int(((pred == 1) & (y_true == 1)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        j   = tpr - fpr
        roc_points.append((fpr, tpr, float(t)))
        if j > best_j:
            best_j = j
            best_t = float(t)

    # AUC via trapezoidal rule (sort by fpr)
    roc_sorted = sorted(roc_points, key=lambda x: x[0])
    # np.trapz was renamed to np.trapezoid in NumPy 2.0
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    auc = float(_trapz([r[1] for r in roc_sorted],
                        [r[0] for r in roc_sorted]))

    return best_t, {
        "optimal_threshold": best_t,
        "youden_j":          round(best_j, 4),
        "roc_auc":           round(auc, 4),
        "roc_points_sample": roc_sorted[::10],   # every 10th for compactness
    }


# ─── Confusion matrix + classification metrics ────────────────────────────────
def classification_report(y_true: np.ndarray, y_pred: np.ndarray, label: str = ""):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy  = (tp + tn) / max(len(y_true), 1)

    print(f"\n{'─'*40}  {label}")
    print(f"  Confusion Matrix:")
    print(f"             Pred BEN  Pred MAL")
    print(f"  True BEN   {tn:7d}   {fp:7d}")
    print(f"  True MAL   {fn:7d}   {tp:7d}")
    print(f"\n  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}  (of predicted malicious, how many are?)")
    print(f"  Recall:    {recall:.4f}  (of actual malicious, how many caught?)")
    print(f"  F1:        {f1:.4f}")

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy":  round(accuracy,  4),
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
    }


# ─── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    # ── Paths ────────────────────────────────────────────────────────────────
    aisecops_root = Path(__file__).parent
    data_path     = aisecops_root / "data" / "fusion_dataset.json"
    models_dir    = aisecops_root / "models"
    models_dir.mkdir(exist_ok=True)

    model_out     = models_dir / "fusion_model.pt"
    threshold_out = models_dir / "fusion_threshold.json"
    metrics_out   = models_dir / "training_metrics.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    # ── Step 1: Load existing ─────────────────────────────────────────────────
    X_syn, y_syn = load_existing_dataset(str(data_path))

    # ── Step 2: Generate live samples ─────────────────────────────────────────
    rng = np.random.default_rng(SEED + 7)
    X_live, y_live = generate_live_samples(n_each=500, rng=rng)

    # ── Step 3: Merge ─────────────────────────────────────────────────────────
    X_all, y_all = merge_datasets(X_syn, y_syn, X_live, y_live)

    # ── Step 4: Distribution analysis ─────────────────────────────────────────
    analyze_distributions(X_syn, y_syn, X_live, y_live, X_all, y_all)

    # ── Step 5: Feature scaling check + gentle clamp ──────────────────────────
    # All features are semantically bounded 0–1. Verify and clip any outliers.
    out_of_range = ((X_all < 0) | (X_all > 1)).sum()
    if out_of_range > 0:
        log.warning(f"[5] {out_of_range} out-of-range values found – clipping to [0,1]")
    X_all = np.clip(X_all, 0.0, 1.0)
    log.info("[5] Feature scaling: all values confirmed in [0,1] — no StandardScaler applied")
    log.info("    (Reason: FusionMLP was trained with raw [0,1] features; "
             "changing scale would break inference compatibility)")

    # ── Train/val/test split (70/15/15) ───────────────────────────────────────
    n = len(y_all)
    n_train = int(n * 0.70)
    n_val   = int(n * 0.15)
    # stratified by class
    mal_idx = np.where(y_all == 1)[0]
    ben_idx = np.where(y_all == 0)[0]
    np.random.shuffle(mal_idx)
    np.random.shuffle(ben_idx)

    def stratified_split(idx, ratios=(0.70, 0.15, 0.15)):
        n = len(idx)
        a = int(n * ratios[0])
        b = int(n * ratios[1])
        return idx[:a], idx[a:a+b], idx[a+b:]

    m_tr, m_va, m_te = stratified_split(mal_idx)
    b_tr, b_va, b_te = stratified_split(ben_idx)

    tr_idx = np.concatenate([m_tr, b_tr]); np.random.shuffle(tr_idx)
    va_idx = np.concatenate([m_va, b_va]); np.random.shuffle(va_idx)
    te_idx = np.concatenate([m_te, b_te]); np.random.shuffle(te_idx)

    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]

    log.info(
        f"    Split → train={len(y_tr)} "
        f"(mal={int(y_tr.sum())}) | "
        f"val={len(y_va)} (mal={int(y_va.sum())}) | "
        f"test={len(y_te)} (mal={int(y_te.sum())})"
    )

    # ── Step 6: Train ─────────────────────────────────────────────────────────
    model, history = train(
        X_tr, y_tr, X_va, y_va,
        device=device,
        epochs=80,
        batch_size=256,
        lr=5e-4,
        weight_decay=1e-4,
        patience=12,
    )

    # ── Step 7 / ROC threshold on validation set ──────────────────────────────
    val_probs        = compute_probs(model, X_va, device)
    opt_thresh, roc  = roc_optimal_threshold(y_va, val_probs)

    log.info(f"[7] ROC on validation set:")
    log.info(f"    AUC = {roc['roc_auc']:.4f}   Optimal threshold = {opt_thresh:.2f}  "
             f"(Youden J = {roc['youden_j']:.4f})")

    # Also run ROC on test set for final AUC
    te_probs        = compute_probs(model, X_te, device)
    _, roc_te       = roc_optimal_threshold(y_te, te_probs)
    log.info(f"    Test AUC = {roc_te['roc_auc']:.4f}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    val_pred  = (val_probs >= opt_thresh).astype(int)
    te_pred   = (te_probs  >= opt_thresh).astype(int)

    val_metrics = classification_report(y_va, val_pred,  "VALIDATION SET")
    te_metrics  = classification_report(y_te, te_pred,   "TEST SET")
    print()

    # ── Step 11: Save artifacts ────────────────────────────────────────────────

    # -- fusion_model.pt --
    save_dict = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "input_size":   6,
            "hidden_sizes": [64, 32],
            "output_size":  1,
        },
        "training_config": {
            "epochs":         len(history),
            "batch_size":     256,
            "learning_rate":  5e-4,
            "weight_decay":   1e-4,
            "seed":           SEED,
            "dataset_size":   len(y_all),
            "live_augmented": True,
        },
        "history": history,
    }
    torch.save(save_dict, model_out)
    log.info(f"[11] Saved model → {model_out}")

    # -- fusion_threshold.json --
    threshold_data = {
        "optimal_threshold": opt_thresh,
        "youden_j":          roc["youden_j"],
        "val_roc_auc":       roc["roc_auc"],
        "test_roc_auc":      roc_te["roc_auc"],
        "note": "Threshold found by maximising Youden J on validation set",
    }
    with open(threshold_out, "w") as f:
        json.dump(threshold_data, f, indent=2)
    log.info(f"       Saved threshold → {threshold_out}")

    # -- training_metrics.json --
    metrics = {
        "dataset": {
            "total_samples":  len(y_all),
            "malicious":      int(y_all.sum()),
            "benign":         int(len(y_all) - y_all.sum()),
            "synthetic_size": len(y_syn),
            "live_augmented_size": len(y_live),
        },
        "training": {
            "epochs_trained": len(history),
            "final_train_loss": history[-1]["tr_loss"],
            "final_val_loss":   history[-1]["val_loss"],
            "history": history,
        },
        "threshold": threshold_data,
        "validation_metrics": val_metrics,
        "test_metrics":       te_metrics,
        "roc_val":            roc,
        "roc_test":           roc_te,
    }
    with open(metrics_out, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"       Saved training metrics → {metrics_out}")

    # ── Step 12: Verify manual test vector ────────────────────────────────────
    print("\n" + "═" * 60)
    print("  STEP 12: Manual vector verification")
    print("  Feature names: " + str(FEATURE_NAMES))
    print(f"  Test vector:   {TEST_VECTOR}")
    tv = torch.FloatTensor([TEST_VECTOR]).to(device)
    model.eval()
    with torch.no_grad():
        logit = model(tv).item()
        score = torch.sigmoid(torch.tensor(logit)).item()

    print(f"\n  Logit:         {logit:.4f}")
    print(f"  Sigmoid score: {score:.4f}")
    print(f"  Threshold:     {opt_thresh:.2f}")
    pred_label = "MALICIOUS" if score >= opt_thresh else "BENIGN"
    print(f"  Prediction:    {pred_label}")

    passed = score >= TEST_VECTOR_EXPECTED_SCORE and pred_label == TEST_VECTOR_EXPECTED_LABEL
    status = "PASS ✓" if passed else "FAIL ✗"
    print(f"\n  Expected score > {TEST_VECTOR_EXPECTED_SCORE} and label = {TEST_VECTOR_EXPECTED_LABEL}")
    print(f"  Result: {status}")

    if not passed:
        log.warning(
            "Test vector score below 0.8. "
            "Consider: (a) more live malicious samples, "
            "(b) lower threshold, or (c) check feature normalization."
        )

    # ── Step 13: ROC curve summary ────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  STEP 13: ROC Curve summary")
    print(f"  Validation AUC = {roc['roc_auc']:.4f}")
    print(f"  Test AUC       = {roc_te['roc_auc']:.4f}")
    print()
    print("  Threshold sweep (every 10th point) on validation set:")
    print(f"  {'Threshold':>9}  {'FPR':>6}  {'TPR':>6}")
    for fpr, tpr, t in roc["roc_points_sample"]:
        marker = " ← optimal" if abs(t - opt_thresh) < 0.015 else ""
        print(f"  {t:9.2f}  {fpr:6.3f}  {tpr:6.3f}{marker}")

    print()
    log.info("=" * 60)
    log.info("Retraining pipeline complete.")
    log.info(f"  Saved: {model_out.name}, {threshold_out.name}, {metrics_out.name}")
    log.info(f"  Optimal threshold: {opt_thresh:.2f}  |  Val AUC: {roc['roc_auc']:.4f}  |  Test AUC: {roc_te['roc_auc']:.4f}")
    log.info(f"  Test vector verification: {status}")

    return passed


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
