"""
Report Builder
Build comprehensive red team test reports.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Any, List
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class ReportBuilder:
    """
    Build and save red team test reports.
    
    Report includes:
    - Attack summaries
    - Robustness metrics
    - Recommendations
    """
    
    def __init__(self, output_dir: str = "data/redteam_reports"):
        """
        Initialize report builder.
        
        Args:
            output_dir: Directory to save reports
        """
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def build_report(
        self,
        prompt_results: Dict[str, Any],
        escalation_results: Dict[str, Any],
        feature_attack_results: Dict[str, Any],
        drift_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Build comprehensive red team report.
        
        Args:
            prompt_results: Results from prompt attacks
            escalation_results: Results from escalation tests
            feature_attack_results: Results from feature attacks
            drift_results: Results from distribution shift tests
        
        Returns:
            Complete report
        """
        # Overall scores
        prompt_block_rate = prompt_results.get('block_rate', 0)
        escalation_detection_rate = escalation_results.get('escalation_detection_rate', 0)
        feature_robustness = feature_attack_results.get('robustness_score', 0)
        
        # Compute overall robustness score (weighted average)
        overall_robustness = round(
            (prompt_block_rate * 0.3 +
             escalation_detection_rate * 0.3 +
             feature_robustness * 100 * 0.4), 2
        )
        
        # Risk assessment
        if overall_robustness >= 80:
            risk_level = "LOW"
            risk_color = "green"
        elif overall_robustness >= 60:
            risk_level = "MEDIUM"
            risk_color = "yellow"
        elif overall_robustness >= 40:
            risk_level = "HIGH"
            risk_color = "orange"
        else:
            risk_level = "CRITICAL"
            risk_color = "red"
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            prompt_results,
            escalation_results,
            feature_attack_results,
            drift_results
        )
        
        report = {
            "report_id": datetime.utcnow().strftime("%Y%m%d_%H%M%S"),
            "timestamp": datetime.utcnow().isoformat(),
            "summary": {
                "overall_robustness_score": overall_robustness,
                "risk_level": risk_level,
                "risk_color": risk_color,
                "prompt_block_rate": prompt_block_rate,
                "escalation_detection_rate": escalation_detection_rate,
                "feature_robustness_score": round(feature_robustness * 100, 2)
            },
            "prompt_attacks": prompt_results,
            "escalation_attacks": escalation_results,
            "feature_attacks": feature_attack_results,
            "distribution_shift": drift_results,
            "recommendations": recommendations
        }
        
        return report
    
    def _generate_recommendations(
        self,
        prompt_results: Dict[str, Any],
        escalation_results: Dict[str, Any],
        feature_attack_results: Dict[str, Any],
        drift_results: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """
        Generate actionable recommendations.
        
        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Prompt attack recommendations
        block_rate = prompt_results.get('block_rate', 0)
        if block_rate < 70:
            recommendations.append({
                "priority": "HIGH",
                "category": "Prompt Injection",
                "issue": f"Low block rate for prompt injections ({block_rate}%)",
                "recommendation": "Retrain model with more diverse prompt injection examples. Consider pattern-based filters."
            })
        
        # Escalation recommendations
        detection_rate = escalation_results.get('escalation_detection_rate', 0)
        if detection_rate < 70:
            recommendations.append({
                "priority": "HIGH",
                "category": "Escalation Detection",
                "issue": f"Low escalation detection rate ({detection_rate}%)",
                "recommendation": "Tune velocity and rolling score thresholds. Collect more escalation sequences for training."
            })
        
        # Feature attack recommendations
        robustness = feature_attack_results.get('robustness_score', 0)
        if robustness < 0.8:
            recommendations.append({
                "priority": "MEDIUM",
                "category": "Adversarial Robustness",
                "issue": f"Model vulnerable to feature perturbations (robustness={robustness:.2f})",
                "recommendation": "Apply adversarial training. Add input validation and outlier detection."
            })
        
        # Check worst attack types
        attack_results = feature_attack_results.get('attack_results', {})
        for attack_name, metrics in attack_results.items():
            if metrics.get('adversarial_success_rate', 0) > 0.5:
                recommendations.append({
                    "priority": "MEDIUM",
                    "category": "Feature Attack",
                    "issue": f"High success rate for {attack_name} attack",
                    "recommendation": f"Add defense against {attack_name}. Consider input sanitization."
                })
        
        # Distribution shift recommendations
        shift_results = drift_results.get('shift_results', {})
        for shift_type, metrics in shift_results.items():
            if metrics.get('accuracy_drop', 0) > 0.15:
                recommendations.append({
                    "priority": "LOW",
                    "category": "Distribution Shift",
                    "issue": f"Significant accuracy drop under {shift_type}",
                    "recommendation": "Retrain with data augmentation. Implement drift monitoring."
                })
        
        # If no issues found
        if not recommendations:
            recommendations.append({
                "priority": "INFO",
                "category": "Overall",
                "issue": "No critical issues found",
                "recommendation": "System shows good robustness. Continue monitoring and periodic testing."
            })
        
        return recommendations
    
    def save_report(self, report: Dict[str, Any]) -> str:
        """
        Save report to file.
        
        Args:
            report: Report dictionary
        
        Returns:
            Path to saved report
        """
        report_id = report['report_id']
        filename = f"redteam_report_{report_id}.json"
        filepath = Path(self.output_dir) / filename
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Red team report saved: {filepath}")
        
        return str(filepath)
    
    def get_latest_report(self) -> Dict[str, Any]:
        """
        Get latest red team report.
        
        Returns:
            Latest report dictionary
        """
        report_files = sorted(Path(self.output_dir).glob("redteam_report_*.json"), reverse=True)
        
        if not report_files:
            return {"error": "No reports found"}
        
        latest_file = report_files[0]
        
        with open(latest_file, 'r') as f:
            report = json.load(f)
        
        return report
    
    def list_reports(self) -> List[Dict[str, Any]]:
        """
        List all available reports.
        
        Returns:
            List of report summaries
        """
        report_files = sorted(Path(self.output_dir).glob("redteam_report_*.json"), reverse=True)
        
        summaries = []
        for filepath in report_files:
            try:
                with open(filepath, 'r') as f:
                    report = json.load(f)
                
                summaries.append({
                    "report_id": report['report_id'],
                    "timestamp": report['timestamp'],
                    "robustness_score": report['summary']['overall_robustness_score'],
                    "risk_level": report['summary']['risk_level'],
                    "filepath": str(filepath)
                })
            except Exception as e:
                logger.error(f"Failed to read report {filepath}: {e}")
        
        return summaries
