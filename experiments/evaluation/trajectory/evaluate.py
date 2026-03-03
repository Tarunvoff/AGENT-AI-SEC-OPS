"""
Evaluation module for Trajectory Transformer model.

Computes comprehensive metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Classification Report
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
import logging
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)
import argparse

from .model import TrajectoryTransformer
from .dataset import TrajectoryDataset, collate_trajectory_batch, load_trajectory_data
from .utils import load_model, EmbeddingGenerator, get_device, setup_logging

logger = logging.getLogger(__name__)


class TrajectoryEvaluator:
    """
    Comprehensive evaluator for trajectory model.
    """
    
    def __init__(
        self,
        model: TrajectoryTransformer,
        device: str = "cuda",
        threshold: float = 0.5
    ):
        """
        Args:
            model: Trained trajectory model
            device: Device for evaluation
            threshold: Classification threshold
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.threshold = threshold
    
    def predict(
        self,
        data_loader: torch.utils.data.DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions for entire dataset.
        
        Args:
            data_loader: Data loader for evaluation
        
        Returns:
            predictions: Binary predictions (0/1)
            probabilities: Probability scores
            labels: Ground truth labels
        """
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        with torch.no_grad():
            for embeddings, masks, labels in data_loader:
                # Move to device
                embeddings = embeddings.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                _, probs = self.model(embeddings, masks)
                predictions = (probs >= self.threshold).long()
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probs.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        return (
            np.array(all_predictions),
            np.array(all_probabilities),
            np.array(all_labels)
        )
    
    def compute_metrics(
        self,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        labels: np.ndarray
    ) -> Dict:
        """
        Compute comprehensive evaluation metrics.
        
        Args:
            predictions: Binary predictions
            probabilities: Probability scores
            labels: Ground truth labels
        
        Returns:
            Dictionary of metrics
        """
        # Basic metrics
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        
        # ROC-AUC
        try:
            roc_auc = roc_auc_score(labels, probabilities)
        except ValueError:
            logger.warning("Could not compute ROC-AUC (single class present?)")
            roc_auc = 0.0
        
        # Confusion matrix
        cm = confusion_matrix(labels, predictions)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        # Specificity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # False positive rate, False negative rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'specificity': float(specificity),
            'false_positive_rate': float(fpr),
            'false_negative_rate': float(fnr),
            'confusion_matrix': {
                'true_negative': int(tn),
                'false_positive': int(fp),
                'false_negative': int(fn),
                'true_positive': int(tp)
            },
            'threshold': self.threshold
        }
        
        return metrics
    
    def evaluate(
        self,
        data_loader: torch.utils.data.DataLoader
    ) -> Dict:
        """
        Full evaluation pipeline.
        
        Args:
            data_loader: Data loader for evaluation
        
        Returns:
            Complete evaluation report
        """
        logger.info("Starting evaluation...")
        
        # Generate predictions
        predictions, probabilities, labels = self.predict(data_loader)
        
        # Compute metrics
        metrics = self.compute_metrics(predictions, probabilities, labels)
        
        # Log results
        logger.info(f"\nEvaluation Results:")
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
        logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        logger.info(f"\nConfusion Matrix:")
        logger.info(f"  TN: {metrics['confusion_matrix']['true_negative']:4d}  "
                   f"FP: {metrics['confusion_matrix']['false_positive']:4d}")
        logger.info(f"  FN: {metrics['confusion_matrix']['false_negative']:4d}  "
                   f"TP: {metrics['confusion_matrix']['true_positive']:4d}")
        
        # Compute classification report
        report = classification_report(
            labels,
            predictions,
            target_names=['Benign', 'Malicious'],
            output_dict=True
        )
        metrics['classification_report'] = report
        
        return metrics
    
    def save_report(
        self,
        metrics: Dict,
        save_path: Path
    ):
        """
        Save evaluation report to JSON.
        
        Args:
            metrics: Evaluation metrics
            save_path: Path to save report
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f"Evaluation report saved to {save_path}")


def evaluate_model(
    model_path: Path,
    data_path: Path,
    save_path: Path,
    batch_size: int = 64,
    threshold: float = 0.5,
    max_seq_len: int = 10,
    device: str = "cuda"
) -> Dict:
    """
    Evaluate a trained trajectory model.
    
    Args:
        model_path: Path to trained model checkpoint
        data_path: Path to test data
        save_path: Path to save evaluation report
        batch_size: Batch size for evaluation
        threshold: Classification threshold
        max_seq_len: Maximum sequence length
        device: Device for evaluation
    
    Returns:
        Evaluation metrics
    """
    # Load model
    logger.info(f"Loading model from {model_path}")
    model = load_model(TrajectoryTransformer, model_path, device=device)
    
    # Load data
    logger.info(f"Loading test data from {data_path}")
    test_data = load_trajectory_data(data_path)
    
    # Create embedding generator
    logger.info("Initializing embedding generator...")
    embedding_generator = EmbeddingGenerator(device=device)
    
    # Create dataset
    test_dataset = TrajectoryDataset(
        test_data,
        embedding_fn=embedding_generator,
        max_seq_len=max_seq_len,
        cache_embeddings=True,
        device=device
    )
    
    # Create data loader
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_trajectory_batch,
        num_workers=0,
        pin_memory=True if device == "cuda" else False
    )
    
    # Create evaluator
    evaluator = TrajectoryEvaluator(
        model=model,
        device=device,
        threshold=threshold
    )
    
    # Evaluate
    metrics = evaluator.evaluate(test_loader)
    
    # Save report
    evaluator.save_report(metrics, save_path)
    
    return metrics


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate Trajectory Transformer Model")
    
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--data", type=str, required=True, help="Path to test data JSON")
    parser.add_argument("--output", type=str, default="models/trajectory_eval_report.json",
                       help="Path to save evaluation report")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--max-seq-len", type=int, default=10, help="Maximum sequence length")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(log_level="INFO")
    device = args.device if torch.cuda.is_available() else "cpu"
    
    # Evaluate
    metrics = evaluate_model(
        model_path=Path(args.model),
        data_path=Path(args.data),
        save_path=Path(args.output),
        batch_size=args.batch_size,
        threshold=args.threshold,
        max_seq_len=args.max_seq_len,
        device=device
    )
    
    logger.info("\nEvaluation completed successfully!")
    logger.info(f"F1 Score: {metrics['f1_score']:.4f}")
    logger.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
