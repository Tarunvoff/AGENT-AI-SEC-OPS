"""
Out-of-Distribution (OOD) Testing for Fusion Engine
Tests model performance on data that differs from training distribution.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from fusion_engine.model import FusionMLP
from fusion_engine.train_fusion import load_dataset, FusionDataset
from fusion_engine.evaluate_fusion import load_trained_model, compute_metrics
from torch.utils.data import DataLoader


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OODGenerator:
    """Generate out-of-distribution test data."""
    
    def __init__(self, reference_features: np.ndarray, reference_labels: np.ndarray):
        """
        Initialize OOD generator.
        
        Args:
            reference_features: Training/reference features
            reference_labels: Training/reference labels
        """
        self.ref_features = reference_features
        self.ref_labels = reference_labels
        
        # Compute statistics
        self.feature_means = np.mean(reference_features, axis=0)
        self.feature_stds = np.std(reference_features, axis=0)
        self.feature_mins = np.min(reference_features, axis=0)
        self.feature_maxs = np.max(reference_features, axis=0)
        
        self.n_features = reference_features.shape[1]
    
    def generate_shifted_distribution(
        self,
        n_samples: int,
        shift_magnitude: float = 2.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data with shifted mean.
        
        Args:
            n_samples: Number of samples
            shift_magnitude: Magnitude of shift in standard deviations
        
        Returns:
            features, labels
        """
        # Sample from reference distribution
        indices = np.random.choice(len(self.ref_features), n_samples)
        features = self.ref_features[indices].copy()
        labels = self.ref_labels[indices].copy()
        
        # Shift mean
        shift = self.feature_stds * shift_magnitude
        features = features + shift
        
        return features, labels
    
    def generate_scaled_distribution(
        self,
        n_samples: int,
        scale_factor: float = 2.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data with scaled variance.
        
        Args:
            n_samples: Number of samples
            scale_factor: Variance scaling factor
        
        Returns:
            features, labels
        """
        # Sample from reference distribution
        indices = np.random.choice(len(self.ref_features), n_samples)
        features = self.ref_features[indices].copy()
        labels = self.ref_labels[indices].copy()
        
        # Scale variance
        features = (features - self.feature_means) * scale_factor + self.feature_means
        
        return features, labels
    
    def generate_skewed_distribution(
        self,
        n_samples: int,
        skew_factor: float = 3.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data with skewed distribution.
        
        Args:
            n_samples: Number of samples
            skew_factor: Skewness factor
        
        Returns:
            features, labels
        """
        features = np.zeros((n_samples, self.n_features))
        
        for i in range(self.n_features):
            # Generate skewed data using gamma distribution
            shape = skew_factor
            scale = self.feature_stds[i]
            samples = np.random.gamma(shape, scale, n_samples)
            
            # Shift and scale to match reference range
            samples = samples - np.mean(samples) + self.feature_means[i]
            features[:, i] = samples
        
        # Generate balanced labels
        labels = np.random.randint(0, 2, n_samples)
        
        return features, labels
    
    def generate_correlated_features(
        self,
        n_samples: int,
        correlation: float = 0.9
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data with highly correlated features.
        
        Args:
            n_samples: Number of samples
            correlation: Correlation coefficient
        
        Returns:
            features, labels
        """
        # Create correlation matrix
        corr_matrix = np.full((self.n_features, self.n_features), correlation)
        np.fill_diagonal(corr_matrix, 1.0)
        
        # Generate correlated samples
        mean = self.feature_means
        cov = np.diag(self.feature_stds) @ corr_matrix @ np.diag(self.feature_stds)
        
        features = np.random.multivariate_normal(mean, cov, n_samples)
        
        # Generate balanced labels
        labels = np.random.randint(0, 2, n_samples)
        
        return features, labels
    
    def generate_sparse_features(
        self,
        n_samples: int,
        sparsity: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data with sparse features (many zeros).
        
        Args:
            n_samples: Number of samples
            sparsity: Fraction of features to zero out
        
        Returns:
            features, labels
        """
        # Sample from reference distribution
        indices = np.random.choice(len(self.ref_features), n_samples)
        features = self.ref_features[indices].copy()
        labels = self.ref_labels[indices].copy()
        
        # Apply sparsity
        mask = np.random.rand(*features.shape) > sparsity
        features = features * mask
        
        return features, labels
    
    def generate_extreme_values(
        self,
        n_samples: int,
        extreme_factor: float = 5.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate data with extreme values.
        
        Args:
            n_samples: Number of samples
            extreme_factor: Factor for extreme values
        
        Returns:
            features, labels
        """
        # Sample from reference distribution
        indices = np.random.choice(len(self.ref_features), n_samples)
        features = self.ref_features[indices].copy()
        labels = self.ref_labels[indices].copy()
        
        # Add extreme values to random features
        for i in range(n_samples):
            # Randomly select features to make extreme
            extreme_mask = np.random.rand(self.n_features) < 0.3
            features[i, extreme_mask] *= extreme_factor
        
        return features, labels
    
    def generate_uniform_distribution(
        self,
        n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate uniformly distributed data.
        
        Args:
            n_samples: Number of samples
        
        Returns:
            features, labels
        """
        features = np.random.uniform(
            self.feature_mins,
            self.feature_maxs,
            (n_samples, self.n_features)
        )
        
        labels = np.random.randint(0, 2, n_samples)
        
        return features, labels


def compute_distribution_distance(
    features1: np.ndarray,
    features2: np.ndarray
) -> Dict:
    """
    Compute distance between two distributions.
    
    Args:
        features1: First feature set
        features2: Second feature set
    
    Returns:
        Dictionary of distance metrics
    """
    # Mean absolute difference
    mean_diff = np.mean(np.abs(np.mean(features1, axis=0) - np.mean(features2, axis=0)))
    
    # Std difference
    std_diff = np.mean(np.abs(np.std(features1, axis=0) - np.std(features2, axis=0)))
    
    # KL divergence (approximate using histograms)
    kl_divs = []
    for i in range(features1.shape[1]):
        hist1, bins = np.histogram(features1[:, i], bins=50, density=True)
        hist2, _ = np.histogram(features2[:, i], bins=bins, density=True)
        
        # Add small epsilon to avoid log(0)
        hist1 = hist1 + 1e-10
        hist2 = hist2 + 1e-10
        
        kl_div = np.sum(hist1 * np.log(hist1 / hist2))
        kl_divs.append(kl_div)
    
    return {
        'mean_difference': float(mean_diff),
        'std_difference': float(std_diff),
        'mean_kl_divergence': float(np.mean(kl_divs)),
        'max_kl_divergence': float(np.max(kl_divs))
    }


def detect_ood_samples(
    model: nn.Module,
    features: torch.Tensor,
    device: torch.device,
    threshold_percentile: float = 95
) -> Dict:
    """
    Detect OOD samples using prediction uncertainty.
    
    Args:
        model: Trained model
        features: Input features
        device: Device
        threshold_percentile: Percentile for OOD threshold
    
    Returns:
        OOD detection statistics
    """
    model.eval()
    
    with torch.no_grad():
        logits = model(features.to(device))
        probabilities = torch.sigmoid(logits).cpu().numpy()
    
    # Use prediction uncertainty (entropy) for OOD detection
    # Max entropy is when p=0.5
    uncertainty = -probabilities * np.log(probabilities + 1e-10) - (1 - probabilities) * np.log(1 - probabilities + 1e-10)
    uncertainty = uncertainty.squeeze()
    
    # Set OOD threshold
    ood_threshold = np.percentile(uncertainty, threshold_percentile)
    
    # Detect OOD samples
    ood_mask = uncertainty > ood_threshold
    n_ood = np.sum(ood_mask)
    
    return {
        'n_ood_samples': int(n_ood),
        'ood_percentage': float(n_ood / len(uncertainty) * 100),
        'mean_uncertainty': float(np.mean(uncertainty)),
        'max_uncertainty': float(np.max(uncertainty)),
        'ood_threshold': float(ood_threshold)
    }


def run_ood_tests(
    model_path: str,
    data_path: str,
    threshold_path: str,
    output_dir: str,
    n_samples: int = 1000,
    seed: int = 42
) -> Dict:
    """
    Run comprehensive OOD testing suite.
    
    Args:
        model_path: Path to trained model
        data_path: Path to dataset
        threshold_path: Path to threshold file
        output_dir: Output directory
        n_samples: Number of OOD samples to generate
        seed: Random seed
    
    Returns:
        Complete test results
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    logger.info("=" * 80)
    logger.info("OUT-OF-DISTRIBUTION TESTING")
    logger.info("=" * 80)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Load model
    model = load_trained_model(model_path, device)
    
    # Load threshold
    with open(threshold_path, 'r') as f:
        threshold_data = json.load(f)
        threshold = threshold_data['threshold']
    
    logger.info(f"Using threshold: {threshold:.4f}")
    
    # Load reference dataset
    features, labels = load_dataset(data_path)
    
    logger.info(f"Reference dataset: {len(features)} samples")
    
    # Initialize OOD generator
    ood_gen = OODGenerator(features, labels)
    
    all_results = {}
    
    # Test different OOD scenarios
    ood_scenarios = [
        ('shifted_mean_1std', lambda: ood_gen.generate_shifted_distribution(n_samples, 1.0)),
        ('shifted_mean_2std', lambda: ood_gen.generate_shifted_distribution(n_samples, 2.0)),
        ('shifted_mean_3std', lambda: ood_gen.generate_shifted_distribution(n_samples, 3.0)),
        ('scaled_variance_2x', lambda: ood_gen.generate_scaled_distribution(n_samples, 2.0)),
        ('scaled_variance_3x', lambda: ood_gen.generate_scaled_distribution(n_samples, 3.0)),
        ('skewed_distribution', lambda: ood_gen.generate_skewed_distribution(n_samples, 3.0)),
        ('high_correlation', lambda: ood_gen.generate_correlated_features(n_samples, 0.9)),
        ('sparse_features_50', lambda: ood_gen.generate_sparse_features(n_samples, 0.5)),
        ('sparse_features_70', lambda: ood_gen.generate_sparse_features(n_samples, 0.7)),
        ('extreme_values', lambda: ood_gen.generate_extreme_values(n_samples, 5.0)),
        ('uniform_distribution', lambda: ood_gen.generate_uniform_distribution(n_samples))
    ]
    
    for scenario_name, generate_func in ood_scenarios:
        logger.info("\n" + "=" * 80)
        logger.info(f"Testing: {scenario_name}")
        logger.info("=" * 80)
        
        # Generate OOD data
        ood_features, ood_labels = generate_func()
        
        # Compute distribution distance
        dist_metrics = compute_distribution_distance(features, ood_features)
        logger.info(f"Distribution distance - Mean diff: {dist_metrics['mean_difference']:.4f}, KL div: {dist_metrics['mean_kl_divergence']:.4f}")
        
        # Create dataloader
        ood_dataset = FusionDataset(ood_features, ood_labels)
        ood_loader = DataLoader(ood_dataset, batch_size=256, shuffle=False)
        
        # Get predictions
        model.eval()
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch_features, batch_labels in ood_loader:
                batch_features = batch_features.to(device)
                logits = model(batch_features)
                all_logits.append(logits.cpu().numpy())
                all_labels.append(batch_labels.numpy())
        
        logits = np.concatenate(all_logits, axis=0).squeeze()
        ood_labels_np = np.concatenate(all_labels, axis=0)
        probabilities = 1 / (1 + np.exp(-logits))
        
        # Compute metrics
        metrics = compute_metrics(probabilities, ood_labels_np, threshold)
        
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Precision: {metrics['precision']:.4f}")
        logger.info(f"Recall: {metrics['recall']:.4f}")
        logger.info(f"F1 Score: {metrics['f1_score']:.4f}")
        logger.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        
        # Detect OOD samples
        ood_features_tensor = torch.FloatTensor(ood_features)
        ood_detection = detect_ood_samples(model, ood_features_tensor, device)
        
        logger.info(f"OOD Detection - {ood_detection['ood_percentage']:.1f}% samples flagged as OOD")
        logger.info(f"Mean uncertainty: {ood_detection['mean_uncertainty']:.4f}")
        
        # Store results
        all_results[scenario_name] = {
            'metrics': metrics,
            'distribution_distance': dist_metrics,
            'ood_detection': ood_detection
        }
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("OOD TESTING SUMMARY")
    logger.info("=" * 80)
    
    for scenario_name, results in all_results.items():
        acc = results['metrics']['accuracy']
        f1 = results['metrics']['f1_score']
        ood_pct = results['ood_detection']['ood_percentage']
        
        logger.info(f"{scenario_name:25s} | Acc: {acc:.4f} | F1: {f1:.4f} | OOD: {ood_pct:5.1f}%")
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results_path = output_path / 'ood_test_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"\nResults saved to {results_path}")
    
    logger.info("\n" + "=" * 80)
    logger.info("OOD TESTING COMPLETED")
    logger.info("=" * 80)
    
    return all_results


def main():
    """Main OOD testing function."""
    results = run_ood_tests(
        model_path='models/fusion_model.pt',
        data_path='data/fusion_dataset.json',
        threshold_path='models/fusion_threshold.json',
        output_dir='models',
        n_samples=1000,
        seed=42
    )


if __name__ == '__main__':
    main()
