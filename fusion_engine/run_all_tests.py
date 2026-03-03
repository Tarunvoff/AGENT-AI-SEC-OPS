"""
Comprehensive Testing Suite for Fusion Engine
Runs all validation tests and generates unified report.
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from fusion_engine.adversarial_test import run_adversarial_tests
from fusion_engine.ood_test import run_ood_tests
from fusion_engine.external_validation import run_external_validation


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def generate_summary_report(
    adversarial_results: Dict,
    ood_results: Dict,
    external_results: Dict
) -> Dict:
    """
    Generate comprehensive summary report.
    
    Args:
        adversarial_results: Adversarial test results
        ood_results: OOD test results
        external_results: External validation results
    
    Returns:
        Summary report
    """
    summary = {
        'adversarial_testing': {
            'total_tests': len([k for k in adversarial_results.keys() if k != 'baseline' and k != 'edge_cases' and k != 'gradient_stability']),
            'baseline_accuracy': adversarial_results['baseline']['accuracy'],
            'baseline_f1': adversarial_results['baseline']['f1_score'],
            'worst_case_accuracy': min(
                [v['accuracy'] for k, v in adversarial_results.items() 
                 if isinstance(v, dict) and 'accuracy' in v and k != 'baseline']
            ),
            'worst_case_f1': min(
                [v['f1_score'] for k, v in adversarial_results.items() 
                 if isinstance(v, dict) and 'f1_score' in v and k != 'baseline']
            ),
            'robustness_score': None
        },
        'ood_testing': {
            'total_tests': len(ood_results),
            'scenarios': list(ood_results.keys()),
            'avg_accuracy': None,
            'avg_f1': None,
            'avg_ood_detection_rate': None
        },
        'external_validation': {
            'total_tests': len([k for k in external_results.keys() if k != 'cross_validation']),
            'scenarios': [k for k in external_results.keys() if k != 'cross_validation'],
            'avg_accuracy': None,
            'avg_f1': None
        }
    }
    
    # Compute adversarial robustness score
    if adversarial_results['baseline']['accuracy'] > 0:
        robustness_scores = []
        for k, v in adversarial_results.items():
            if isinstance(v, dict) and 'accuracy' in v and k != 'baseline':
                score = v['accuracy'] / adversarial_results['baseline']['accuracy']
                robustness_scores.append(score)
        
        if robustness_scores:
            summary['adversarial_testing']['robustness_score'] = sum(robustness_scores) / len(robustness_scores)
    
    # Compute OOD averages
    ood_accuracies = []
    ood_f1s = []
    ood_detection_rates = []
    
    for scenario_name, results in ood_results.items():
        if 'metrics' in results:
            ood_accuracies.append(results['metrics']['accuracy'])
            ood_f1s.append(results['metrics']['f1_score'])
        if 'ood_detection' in results:
            ood_detection_rates.append(results['ood_detection']['ood_percentage'])
    
    if ood_accuracies:
        summary['ood_testing']['avg_accuracy'] = sum(ood_accuracies) / len(ood_accuracies)
        summary['ood_testing']['avg_f1'] = sum(ood_f1s) / len(ood_f1s)
    
    if ood_detection_rates:
        summary['ood_testing']['avg_ood_detection_rate'] = sum(ood_detection_rates) / len(ood_detection_rates)
    
    # Compute external validation averages
    ext_accuracies = []
    ext_f1s = []
    
    for scenario_name, results in external_results.items():
        if 'metrics' in results:
            ext_accuracies.append(results['metrics']['accuracy'])
            ext_f1s.append(results['metrics']['f1_score'])
    
    if ext_accuracies:
        summary['external_validation']['avg_accuracy'] = sum(ext_accuracies) / len(ext_accuracies)
        summary['external_validation']['avg_f1'] = sum(ext_f1s) / len(ext_f1s)
    
    return summary


def print_summary(summary: Dict):
    """
    Print formatted summary report.
    
    Args:
        summary: Summary dictionary
    """
    logger.info("\n" + "=" * 80)
    logger.info("COMPREHENSIVE TESTING SUMMARY")
    logger.info("=" * 80)
    
    # Adversarial Testing
    logger.info("\n" + "─" * 80)
    logger.info("ADVERSARIAL STRESS TESTING")
    logger.info("─" * 80)
    adv = summary['adversarial_testing']
    logger.info(f"Total Tests:         {adv['total_tests']}")
    logger.info(f"Baseline Accuracy:   {adv['baseline_accuracy']:.4f}")
    logger.info(f"Baseline F1:         {adv['baseline_f1']:.4f}")
    logger.info(f"Worst Case Accuracy: {adv['worst_case_accuracy']:.4f}")
    logger.info(f"Worst Case F1:       {adv['worst_case_f1']:.4f}")
    if adv['robustness_score'] is not None:
        logger.info(f"Robustness Score:    {adv['robustness_score']:.4f} (avg. accuracy retention)")
    
    # OOD Testing
    logger.info("\n" + "─" * 80)
    logger.info("OUT-OF-DISTRIBUTION TESTING")
    logger.info("─" * 80)
    ood = summary['ood_testing']
    logger.info(f"Total Tests:         {ood['total_tests']}")
    if ood['avg_accuracy'] is not None:
        logger.info(f"Average Accuracy:    {ood['avg_accuracy']:.4f}")
        logger.info(f"Average F1:          {ood['avg_f1']:.4f}")
    if ood['avg_ood_detection_rate'] is not None:
        logger.info(f"Avg OOD Detection:   {ood['avg_ood_detection_rate']:.2f}%")
    
    # External Validation
    logger.info("\n" + "─" * 80)
    logger.info("EXTERNAL VALIDATION")
    logger.info("─" * 80)
    ext = summary['external_validation']
    logger.info(f"Total Tests:         {ext['total_tests']}")
    if ext['avg_accuracy'] is not None:
        logger.info(f"Average Accuracy:    {ext['avg_accuracy']:.4f}")
        logger.info(f"Average F1:          {ext['avg_f1']:.4f}")
    
    # Overall Assessment
    logger.info("\n" + "─" * 80)
    logger.info("OVERALL ASSESSMENT")
    logger.info("─" * 80)
    
    # Compute overall score
    scores = []
    if adv['robustness_score'] is not None:
        scores.append(adv['robustness_score'])
    if ood['avg_accuracy'] is not None:
        scores.append(ood['avg_accuracy'] / adv['baseline_accuracy'])
    if ext['avg_accuracy'] is not None:
        scores.append(ext['avg_accuracy'] / adv['baseline_accuracy'])
    
    if scores:
        overall_score = sum(scores) / len(scores)
        logger.info(f"Overall Robustness:  {overall_score:.4f}")
        
        if overall_score >= 0.95:
            status = "EXCELLENT - Production Ready"
        elif overall_score >= 0.90:
            status = "GOOD - Minor degradation under stress"
        elif overall_score >= 0.80:
            status = "ACCEPTABLE - Moderate degradation under stress"
        else:
            status = "NEEDS IMPROVEMENT - Significant degradation"
        
        logger.info(f"Status:              {status}")
    
    logger.info("=" * 80)


def run_all_tests(
    model_path: str = 'models/fusion_model.pt',
    data_path: str = 'data/fusion_dataset.json',
    threshold_path: str = 'models/fusion_threshold.json',
    output_dir: str = 'models',
    seed: int = 42
) -> Dict:
    """
    Run all comprehensive tests.
    
    Args:
        model_path: Path to trained model
        data_path: Path to dataset
        threshold_path: Path to threshold file
        output_dir: Output directory
        seed: Random seed
    
    Returns:
        All test results
    """
    start_time = time.time()
    
    logger.info("=" * 80)
    logger.info("FUSION ENGINE - COMPREHENSIVE TESTING SUITE")
    logger.info("=" * 80)
    logger.info(f"Model: {model_path}")
    logger.info(f"Data: {data_path}")
    logger.info(f"Threshold: {threshold_path}")
    logger.info("=" * 80)
    
    all_results = {}
    
    # Run adversarial tests
    try:
        logger.info("\n" + "█" * 80)
        logger.info("PHASE 1: ADVERSARIAL STRESS TESTING")
        logger.info("█" * 80)
        adversarial_results = run_adversarial_tests(
            model_path, data_path, threshold_path, output_dir, seed=seed
        )
        all_results['adversarial'] = adversarial_results
        logger.info("✓ Adversarial testing completed")
    except Exception as e:
        logger.error(f"✗ Adversarial testing failed: {e}")
        adversarial_results = {}
    
    # Run OOD tests
    try:
        logger.info("\n" + "█" * 80)
        logger.info("PHASE 2: OUT-OF-DISTRIBUTION TESTING")
        logger.info("█" * 80)
        ood_results = run_ood_tests(
            model_path, data_path, threshold_path, output_dir, n_samples=1000, seed=seed
        )
        all_results['ood'] = ood_results
        logger.info("✓ OOD testing completed")
    except Exception as e:
        logger.error(f"✗ OOD testing failed: {e}")
        ood_results = {}
    
    # Run external validation
    try:
        logger.info("\n" + "█" * 80)
        logger.info("PHASE 3: EXTERNAL VALIDATION")
        logger.info("█" * 80)
        external_results = run_external_validation(
            model_path, data_path, threshold_path, output_dir, n_samples=1000, seed=seed
        )
        all_results['external'] = external_results
        logger.info("✓ External validation completed")
    except Exception as e:
        logger.error(f"✗ External validation failed: {e}")
        external_results = {}
    
    # Generate summary
    if adversarial_results and ood_results and external_results:
        summary = generate_summary_report(adversarial_results, ood_results, external_results)
        all_results['summary'] = summary
        
        # Print summary
        print_summary(summary)
        
        # Save comprehensive report
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        comprehensive_path = output_path / 'comprehensive_test_report.json'
        with open(comprehensive_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        logger.info(f"\nComprehensive report saved to {comprehensive_path}")
    
    total_time = time.time() - start_time
    
    logger.info("\n" + "=" * 80)
    logger.info(f"ALL TESTS COMPLETED IN {total_time:.2f}s")
    logger.info("=" * 80)
    
    return all_results


def main():
    """Main testing function."""
    results = run_all_tests(
        model_path='models/fusion_model.pt',
        data_path='data/fusion_dataset.json',
        threshold_path='models/fusion_threshold.json',
        output_dir='models',
        seed=42
    )


if __name__ == '__main__':
    main()
