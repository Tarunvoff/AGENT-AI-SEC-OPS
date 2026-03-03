"""
Adversarial Stress Testing for Fusion Engine
Tests model robustness against adversarial perturbations and edge cases.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from fusion_engine.model import FusionMLP
from fusion_engine.train_fusion import load_dataset, create_dataloaders
from fusion_engine.evaluate_fusion import load_trained_model, get_predictions, compute_metrics


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class AdversarialTester:
    """Adversarial testing for fusion model."""
    
    def __init__(self, model: nn.Module, device: torch.device, threshold: float):
        """
        Initialize adversarial tester.
        
        Args:
            model: Trained model
            device: Device
            threshold: Decision threshold
        """
        self.model = model
        self.device = device
        self.threshold = threshold
        self.model.eval()
    
    def fgsm_attack(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        epsilon: float = 0.1
    ) -> torch.Tensor:
        """
        Fast Gradient Sign Method (FGSM) attack.
        
        Args:
            features: Input features
            labels: True labels
            epsilon: Perturbation magnitude
        
        Returns:
            Adversarial examples
        """
        features = features.clone().detach().requires_grad_(True)
        labels = labels.clone().detach().unsqueeze(1)
        
        # Forward pass
        logits = self.model(features)
        loss = nn.BCEWithLogitsLoss()(logits, labels)
        
        # Backward pass
        self.model.zero_grad()
        loss.backward()
        
        # Generate adversarial examples
        data_grad = features.grad.data
        perturbed_features = features + epsilon * data_grad.sign()
        
        # Clip to valid range [0, 1] for normalized features
        perturbed_features = torch.clamp(perturbed_features, 0, 1)
        
        return perturbed_features.detach()
    
    def pgd_attack(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        epsilon: float = 0.1,
        alpha: float = 0.01,
        num_iter: int = 10
    ) -> torch.Tensor:
        """
        Projected Gradient Descent (PGD) attack.
        
        Args:
            features: Input features
            labels: True labels
            epsilon: Maximum perturbation
            alpha: Step size
            num_iter: Number of iterations
        
        Returns:
            Adversarial examples
        """
        original_features = features.clone().detach()
        perturbed_features = features.clone().detach().requires_grad_(True)
        labels = labels.clone().detach().unsqueeze(1)
        
        for i in range(num_iter):
            perturbed_features.requires_grad_(True)
            
            # Forward pass
            logits = self.model(perturbed_features)
            loss = nn.BCEWithLogitsLoss()(logits, labels)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()
            
            # Update perturbation
            data_grad = perturbed_features.grad.data
            perturbed_features = perturbed_features + alpha * data_grad.sign()
            
            # Project back to epsilon ball
            perturbation = torch.clamp(
                perturbed_features - original_features,
                -epsilon,
                epsilon
            )
            perturbed_features = torch.clamp(original_features + perturbation, 0, 1)
            perturbed_features = perturbed_features.detach()
        
        return perturbed_features
    
    def noise_injection(
        self,
        features: torch.Tensor,
        noise_level: float = 0.1
    ) -> torch.Tensor:
        """
        Inject Gaussian noise into features.
        
        Args:
            features: Input features
            noise_level: Standard deviation of noise
        
        Returns:
            Noisy features
        """
        noise = torch.randn_like(features) * noise_level
        noisy_features = features + noise
        noisy_features = torch.clamp(noisy_features, 0, 1)
        return noisy_features
    
    def feature_dropout(
        self,
        features: torch.Tensor,
        dropout_rate: float = 0.3
    ) -> torch.Tensor:
        """
        Randomly drop features (set to 0).
        
        Args:
            features: Input features
            dropout_rate: Fraction of features to drop
        
        Returns:
            Features with dropout
        """
        mask = (torch.rand_like(features) > dropout_rate).float()
        return features * mask
    
    def evaluate_attack(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        attack_name: str
    ) -> Dict:
        """
        Evaluate model on adversarial examples.
        
        Args:
            features: Adversarial features
            labels: True labels
        
        Returns:
            Metrics dictionary
        """
        with torch.no_grad():
            logits = self.model(features)
            probabilities = torch.sigmoid(logits).cpu().numpy().squeeze()
            labels_np = labels.cpu().numpy()
        
        metrics = compute_metrics(probabilities, labels_np, self.threshold)
        metrics['attack_name'] = attack_name
        
        return metrics


def test_edge_cases(
    model: nn.Module,
    device: torch.device,
    threshold: float
) -> Dict:
    """
    Test model on edge case inputs.
    
    Args:
        model: Trained model
        device: Device
        threshold: Decision threshold
    
    Returns:
        Results dictionary
    """
    logger.info("Testing edge cases...")
    
    edge_cases = {
        'all_zeros': np.zeros((100, 6)),
        'all_ones': np.ones((100, 6)),
        'all_half': np.ones((100, 6)) * 0.5,
        'extreme_high': np.ones((100, 6)) * 10.0,
        'extreme_low': np.ones((100, 6)) * -10.0,
        'random_uniform': np.random.uniform(0, 1, (100, 6)),
        'random_normal': np.clip(np.random.randn(100, 6), 0, 1)
    }
    
    results = {}
    
    for case_name, features in edge_cases.items():
        features_tensor = torch.FloatTensor(features).to(device)
        
        with torch.no_grad():
            logits = model(features_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()
        
        results[case_name] = {
            'mean_prob': float(np.mean(probabilities)),
            'std_prob': float(np.std(probabilities)),
            'min_prob': float(np.min(probabilities)),
            'max_prob': float(np.max(probabilities)),
            'above_threshold': int(np.sum(probabilities >= threshold))
        }
        
        logger.info(
            f"{case_name:20s} - Mean: {results[case_name]['mean_prob']:.4f}, "
            f"Std: {results[case_name]['std_prob']:.4f}, "
            f"Above threshold: {results[case_name]['above_threshold']}/100"
        )
    
    return results


def test_gradient_stability(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor
) -> Dict:
    """
    Test gradient stability and magnitude.
    
    Args:
        model: Trained model
        features: Input features
        labels: True labels
    
    Returns:
        Gradient statistics
    """
    logger.info("Testing gradient stability...")
    
    features = features.clone().detach().requires_grad_(True)
    labels = labels.unsqueeze(1)
    
    # Forward pass
    logits = model(features)
    loss = nn.BCEWithLogitsLoss()(logits, labels)
    
    # Backward pass
    model.zero_grad()
    loss.backward()
    
    # Analyze gradients
    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.norm().item()
            grad_norms.append(grad_norm)
    
    results = {
        'mean_grad_norm': float(np.mean(grad_norms)),
        'max_grad_norm': float(np.max(grad_norms)),
        'min_grad_norm': float(np.min(grad_norms)),
        'std_grad_norm': float(np.std(grad_norms))
    }
    
    logger.info(f"Gradient norm - Mean: {results['mean_grad_norm']:.6f}, Max: {results['max_grad_norm']:.6f}")
    
    return results


def run_adversarial_tests(
    model_path: str,
    data_path: str,
    threshold_path: str,
    output_dir: str,
    batch_size: int = 256,
    seed: int = 42
) -> Dict:
    """
    Run comprehensive adversarial testing suite.
    
    Args:
        model_path: Path to trained model
        data_path: Path to dataset
        threshold_path: Path to threshold file
        output_dir: Output directory
        batch_size: Batch size
        seed: Random seed
    
    Returns:
        Complete test results
    """
    logger.info("=" * 80)
    logger.info("ADVERSARIAL STRESS TESTING")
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
    
    # Load dataset
    features, labels = load_dataset(data_path)
    
    # Create test loader
    _, _, test_loader = create_dataloaders(
        features, labels, batch_size=batch_size, seed=seed
    )
    
    # Get test data
    test_features, test_labels = [], []
    for batch_features, batch_labels in test_loader:
        test_features.append(batch_features)
        test_labels.append(batch_labels)
    
    test_features = torch.cat(test_features, dim=0).to(device)
    test_labels = torch.cat(test_labels, dim=0).to(device)
    
    # Normalize features to [0, 1] for adversarial attacks
    test_features_min = test_features.min(dim=0, keepdim=True)[0]
    test_features_max = test_features.max(dim=0, keepdim=True)[0]
    test_features_normalized = (test_features - test_features_min) / (test_features_max - test_features_min + 1e-8)
    
    logger.info(f"Test samples: {len(test_labels)}")
    
    # Initialize tester
    tester = AdversarialTester(model, device, threshold)
    
    # Baseline performance
    logger.info("\n" + "=" * 80)
    logger.info("BASELINE PERFORMANCE")
    logger.info("=" * 80)
    
    with torch.no_grad():
        baseline_logits = model(test_features)
        baseline_probs = torch.sigmoid(baseline_logits).cpu().numpy().squeeze()
        baseline_labels = test_labels.cpu().numpy()
    
    baseline_metrics = compute_metrics(baseline_probs, baseline_labels, threshold)
    logger.info(f"Accuracy: {baseline_metrics['accuracy']:.4f}")
    logger.info(f"F1 Score: {baseline_metrics['f1_score']:.4f}")
    logger.info(f"ROC-AUC: {baseline_metrics['roc_auc']:.4f}")
    
    all_results = {'baseline': baseline_metrics}
    
    # FGSM Attacks
    logger.info("\n" + "=" * 80)
    logger.info("FGSM ATTACKS")
    logger.info("=" * 80)
    
    for epsilon in [0.05, 0.1, 0.2, 0.3]:
        logger.info(f"\nFGSM with epsilon={epsilon:.2f}")
        adv_features = tester.fgsm_attack(test_features_normalized, test_labels, epsilon)
        
        # Denormalize
        adv_features_denorm = adv_features * (test_features_max - test_features_min + 1e-8) + test_features_min
        
        metrics = tester.evaluate_attack(adv_features_denorm, test_labels, f'fgsm_eps_{epsilon}')
        all_results[f'fgsm_eps_{epsilon}'] = metrics
        
        logger.info(f"Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    
    # PGD Attacks
    logger.info("\n" + "=" * 80)
    logger.info("PGD ATTACKS")
    logger.info("=" * 80)
    
    for epsilon in [0.05, 0.1, 0.2]:
        logger.info(f"\nPGD with epsilon={epsilon:.2f}")
        adv_features = tester.pgd_attack(test_features_normalized, test_labels, epsilon)
        
        # Denormalize
        adv_features_denorm = adv_features * (test_features_max - test_features_min + 1e-8) + test_features_min
        
        metrics = tester.evaluate_attack(adv_features_denorm, test_labels, f'pgd_eps_{epsilon}')
        all_results[f'pgd_eps_{epsilon}'] = metrics
        
        logger.info(f"Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    
    # Noise Injection
    logger.info("\n" + "=" * 80)
    logger.info("NOISE INJECTION")
    logger.info("=" * 80)
    
    for noise_level in [0.05, 0.1, 0.2, 0.3]:
        logger.info(f"\nGaussian noise with std={noise_level:.2f}")
        noisy_features = tester.noise_injection(test_features_normalized, noise_level)
        
        # Denormalize
        noisy_features_denorm = noisy_features * (test_features_max - test_features_min + 1e-8) + test_features_min
        
        metrics = tester.evaluate_attack(noisy_features_denorm, test_labels, f'noise_{noise_level}')
        all_results[f'noise_{noise_level}'] = metrics
        
        logger.info(f"Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    
    # Feature Dropout
    logger.info("\n" + "=" * 80)
    logger.info("FEATURE DROPOUT")
    logger.info("=" * 80)
    
    for dropout_rate in [0.1, 0.3, 0.5]:
        logger.info(f"\nFeature dropout rate={dropout_rate:.1f}")
        dropout_features = tester.feature_dropout(test_features_normalized, dropout_rate)
        
        # Denormalize
        dropout_features_denorm = dropout_features * (test_features_max - test_features_min + 1e-8) + test_features_min
        
        metrics = tester.evaluate_attack(dropout_features_denorm, test_labels, f'dropout_{dropout_rate}')
        all_results[f'dropout_{dropout_rate}'] = metrics
        
        logger.info(f"Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    
    # Edge Cases
    logger.info("\n" + "=" * 80)
    logger.info("EDGE CASE TESTING")
    logger.info("=" * 80)
    
    edge_results = test_edge_cases(model, device, threshold)
    all_results['edge_cases'] = edge_results
    
    # Gradient Stability
    logger.info("\n" + "=" * 80)
    logger.info("GRADIENT STABILITY")
    logger.info("=" * 80)
    
    grad_results = test_gradient_stability(model, test_features[:100], test_labels[:100])
    all_results['gradient_stability'] = grad_results
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results_path = output_path / 'adversarial_test_results.json'
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"\nResults saved to {results_path}")
    
    logger.info("\n" + "=" * 80)
    logger.info("ADVERSARIAL TESTING COMPLETED")
    logger.info("=" * 80)
    
    return all_results


def main():
    """Main adversarial testing function."""
    results = run_adversarial_tests(
        model_path='models/fusion_model.pt',
        data_path='data/fusion_dataset.json',
        threshold_path='models/fusion_threshold.json',
        output_dir='models',
        batch_size=256,
        seed=42
    )


if __name__ == '__main__':
    main()
