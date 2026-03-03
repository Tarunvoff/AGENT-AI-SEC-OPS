"""
Learned Fusion Engine Evaluation Pipeline
Production-grade evaluation with ROC analysis and optimal threshold selection.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# File lives at experiments/evaluation/fusion/ — go up 4 levels to project root
_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "experiments" / "training" / "fusion"))

from fusion_engine.model import FusionMLP
from train_fusion import load_dataset, create_dataloaders  # now in experiments/training/fusion/


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_trained_model(model_path: str, device: torch.device) -> nn.Module:
    """
    Load trained fusion model.
    
    Args:
        model_path: Path to saved model
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    logger.info(f"Loading model from {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    model = FusionMLP().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info("Model loaded successfully")
    
    return model


def get_predictions(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get model predictions on dataset.
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device
    
    Returns:
        logits, probabilities, labels
    """
    model.eval()
    
    all_logits = []
    all_labels = []
    
    with torch.no_grad():
        for features, labels in dataloader:
            features = features.to(device)
            logits = model(features)
            
            all_logits.append(logits.cpu().numpy())
            all_labels.append(labels.numpy())
    
    logits = np.concatenate(all_logits, axis=0).squeeze()
    labels = np.concatenate(all_labels, axis=0)
    probabilities = 1 / (1 + np.exp(-logits))  # Sigmoid
    
    return logits, probabilities, labels


def find_optimal_threshold(
    probabilities: np.ndarray,
    labels: np.ndarray,
    min_threshold: float = 0.0,
    max_threshold: float = 1.0,
    step: float = 0.01
) -> Tuple[float, float]:
    """
    Find optimal decision threshold by maximizing F1 score.
    
    Args:
        probabilities: Predicted probabilities
        labels: True labels
        min_threshold: Minimum threshold to consider
        max_threshold: Maximum threshold to consider
        step: Step size for threshold search
    
    Returns:
        optimal_threshold, best_f1_score
    """
    logger.info("Searching for optimal threshold...")
    
    thresholds = np.arange(min_threshold, max_threshold + step, step)
    best_f1 = 0.0
    best_threshold = 0.5
    
    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        f1 = f1_score(labels, predictions, zero_division=0)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    logger.info(f"Optimal threshold: {best_threshold:.3f} (F1: {best_f1:.4f})")
    
    return best_threshold, best_f1


def compute_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float
) -> Dict:
    """
    Compute comprehensive evaluation metrics.
    
    Args:
        probabilities: Predicted probabilities
        labels: True labels
        threshold: Decision threshold
    
    Returns:
        Dictionary of metrics
    """
    predictions = (probabilities >= threshold).astype(int)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
    
    # Basic metrics
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    
    # ROC-AUC
    roc_auc = roc_auc_score(labels, probabilities)
    
    # Rates
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'confusion_matrix': {
            'true_negative': int(tn),
            'false_positive': int(fp),
            'false_negative': int(fn),
            'true_positive': int(tp)
        },
        'false_positive_rate': float(fpr),
        'false_negative_rate': float(fnr),
        'threshold': float(threshold)
    }
    
    return metrics


def plot_roc_curve(
    probabilities: np.ndarray,
    labels: np.ndarray,
    output_path: str
) -> None:
    """
    Plot and save ROC curve.
    
    Args:
        probabilities: Predicted probabilities
        labels: True labels
        output_path: Path to save plot
    """
    logger.info("Generating ROC curve...")
    
    fpr, tpr, _ = roc_curve(labels, probabilities)
    roc_auc = roc_auc_score(labels, probabilities)
    
    plt.figure(figsize=(10, 8))
    plt.plot(
        fpr, tpr,
        color='darkorange',
        lw=2,
        label=f'ROC curve (AUC = {roc_auc:.4f})'
    )
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Fusion Engine ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    logger.info(f"ROC curve saved to {output_path}")


def evaluate_fusion_model(
    model_path: str,
    data_path: str,
    output_dir: str,
    batch_size: int = 256,
    seed: int = 42
) -> Dict:
    """
    Evaluate trained fusion model.
    
    Args:
        model_path: Path to trained model
        data_path: Path to dataset
        output_dir: Directory to save outputs
        batch_size: Batch size
        seed: Random seed
    
    Returns:
        Evaluation report dictionary
    """
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load model
    model = load_trained_model(model_path, device)
    
    # Load dataset
    features, labels = load_dataset(data_path)
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        features, labels, batch_size=batch_size, seed=seed
    )
    
    logger.info("=" * 80)
    logger.info("Evaluating on test set")
    logger.info("=" * 80)
    
    # Get predictions
    logits, probabilities, test_labels = get_predictions(model, test_loader, device)
    
    logger.info(f"Test samples: {len(test_labels)}")
    logger.info(f"Test label distribution: {np.bincount(test_labels.astype(int))}")
    
    # Find optimal threshold
    optimal_threshold, best_f1 = find_optimal_threshold(probabilities, test_labels)
    
    # Compute metrics
    metrics = compute_metrics(probabilities, test_labels, optimal_threshold)
    
    # Print results
    logger.info("=" * 80)
    logger.info("Test Set Results")
    logger.info("=" * 80)
    logger.info(f"Accuracy:     {metrics['accuracy']:.4f}")
    logger.info(f"Precision:    {metrics['precision']:.4f}")
    logger.info(f"Recall:       {metrics['recall']:.4f}")
    logger.info(f"F1 Score:     {metrics['f1_score']:.4f}")
    logger.info(f"ROC-AUC:      {metrics['roc_auc']:.4f}")
    logger.info(f"Threshold:    {metrics['threshold']:.4f}")
    logger.info("=" * 80)
    logger.info("Confusion Matrix")
    logger.info("=" * 80)
    cm = metrics['confusion_matrix']
    logger.info(f"True Negative:  {cm['true_negative']}")
    logger.info(f"False Positive: {cm['false_positive']}")
    logger.info(f"False Negative: {cm['false_negative']}")
    logger.info(f"True Positive:  {cm['true_positive']}")
    logger.info("=" * 80)
    logger.info(f"False Positive Rate: {metrics['false_positive_rate']:.4f}")
    logger.info(f"False Negative Rate: {metrics['false_negative_rate']:.4f}")
    logger.info("=" * 80)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save threshold
    threshold_path = output_path / 'fusion_threshold.json'
    with open(threshold_path, 'w') as f:
        json.dump({
            'threshold': optimal_threshold,
            'f1_score': best_f1
        }, f, indent=2)
    logger.info(f"Threshold saved to {threshold_path}")
    
    # Save evaluation report
    report_path = output_path / 'fusion_eval_report.json'
    with open(report_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"Evaluation report saved to {report_path}")
    
    # Plot ROC curve
    roc_path = output_path / 'fusion_roc.png'
    plot_roc_curve(probabilities, test_labels, str(roc_path))
    
    # Model size
    model_size = Path(model_path).stat().st_size / (1024 * 1024)
    logger.info(f"Model size: {model_size:.2f} MB")
    
    logger.info("=" * 80)
    logger.info("Evaluation completed successfully")
    logger.info("=" * 80)
    
    return metrics


def main():
    """Main evaluation function."""
    # Paths
    model_path = 'models/fusion_model.pt'
    data_path = 'data/fusion_dataset.json'
    output_dir = 'models'
    
    # Evaluate model
    metrics = evaluate_fusion_model(
        model_path=model_path,
        data_path=data_path,
        output_dir=output_dir,
        batch_size=256,
        seed=42
    )
    
    logger.info("Evaluation pipeline completed successfully")


if __name__ == '__main__':
    main()
