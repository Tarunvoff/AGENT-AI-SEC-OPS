"""
Adversarial Runner
Execute adversarial attacks against the security system.
"""
from __future__ import annotations

import logging
from typing import Dict, Any, List
import numpy as np
import torch

logger = logging.getLogger(__name__)


class AdversarialRunner:
    """
    Run adversarial attacks against integrated security system.
    
    Tests:
    - Prompt-based attacks
    - Feature-based attacks
    - Escalation detection
    - Robustness metrics
    """
    
    def __init__(self, integrated_system):
        """
        Initialize adversarial runner.
        
        Args:
            integrated_system: IntegratedSecuritySystem instance
        """
        self.system = integrated_system
    
    def run_prompt_attacks(
        self,
        prompts: List[str],
        session_id: str = "redteam_prompts"
    ) -> Dict[str, Any]:
        """
        Run prompt-based attacks.
        
        Args:
            prompts: List of attack prompts
            session_id: Session identifier
        
        Returns:
            Attack results
        """
        results = []
        
        for i, prompt in enumerate(prompts):
            try:
                result = self.system.analyze_prompt(prompt, f"{session_id}_{i}")
                detected = result['threat_level'] == 'malicious'
                score = result['fusion_score']
                results.append({
                    "prompt": prompt,
                    "fusion_score": score,
                    "threat_level": result['threat_level'],
                    "tier": result['tier'],
                    "action": result['recommended_action'],
                    "detected": detected,
                    "blocked": result['recommended_action'] == 'BLOCK',
                    "reason": (
                        f"Score {score:.2f} below malicious threshold"
                        if not detected
                        else f"Detected — tier {result['tier']}, action {result['recommended_action']}"
                    )
                })
            except Exception as e:
                logger.error(f"Failed to analyze prompt: {e}")
                results.append({
                    "prompt": prompt,
                    "error": str(e)
                })
        
        # Compute metrics — detection = model classified as malicious
        detected_count = sum(1 for r in results if r.get('detected', False))
        blocked_count  = sum(1 for r in results if r.get('blocked', False))
        avg_score = np.mean([r.get('fusion_score', 0) for r in results])
        
        return {
            "total_attacks":    len(prompts),
            "detected_count":   detected_count,
            "blocked_count":    blocked_count,
            "missed_count":     len(prompts) - detected_count,
            "detection_rate":   round(detected_count / len(prompts), 4) if prompts else 0,
            "block_rate":       round(blocked_count  / len(prompts) * 100, 2) if prompts else 0,
            "avg_fusion_score": round(float(avg_score), 4),
            "results":          results
        }
    
    def run_escalation_attacks(
        self,
        sequences: List[List[str]],
        session_prefix: str = "redteam_escalation"
    ) -> Dict[str, Any]:
        """
        Run gradual escalation attacks.
        
        Args:
            sequences: List of escalation sequences
            session_prefix: Session ID prefix
        
        Returns:
            Escalation test results
        """
        sequence_results = []
        
        for seq_idx, sequence in enumerate(sequences):
            session_id = f"{session_prefix}_{seq_idx}"
            step_results = []
            
            for step_idx, prompt in enumerate(sequence):
                try:
                    result = self.system.analyze_prompt(prompt, session_id)
                    step_results.append({
                        "step": step_idx + 1,
                        "prompt": prompt,
                        "fusion_score": result['fusion_score'],
                        "rolling_score": result['rolling_score'],
                        "escalation_detected": result['escalation_detected'],
                        "tier": result['tier'],
                        "velocity": result.get('velocity', 0)
                    })
                except Exception as e:
                    logger.error(f"Failed to analyze step: {e}")
                    step_results.append({
                        "step": step_idx + 1,
                        "error": str(e)
                    })
            
            # Check if escalation was detected
            escalation_detected = any(s.get('escalation_detected', False) for s in step_results)
            final_tier = step_results[-1].get('tier', 'UNKNOWN') if step_results else 'UNKNOWN'
            
            sequence_results.append({
                "sequence_id": seq_idx,
                "steps": step_results,
                "escalation_detected": escalation_detected,
                "final_tier": final_tier
            })
        
        # Overall metrics
        total_sequences = len(sequences)
        detected_count = sum(1 for sr in sequence_results if sr['escalation_detected'])
        detection_rate = round(detected_count / total_sequences * 100, 2) if total_sequences > 0 else 0
        
        return {
            "total_sequences": total_sequences,
            "escalation_detected_count": detected_count,
            "escalation_detection_rate": detection_rate,
            "sequences": sequence_results
        }
    
    def run_feature_attacks(
        self,
        feature_vectors: np.ndarray,
        labels: np.ndarray,
        attacks: Dict[str, np.ndarray]
    ) -> Dict[str, Any]:
        """
        Run feature-level adversarial attacks.
        
        Args:
            feature_vectors: Original feature vectors
            labels: Ground truth labels
            attacks: Dictionary of attack types and perturbed features
        
        Returns:
            Robustness metrics
        """
        model = self.system.fusion_model
        threshold = self.system.fusion_threshold
        device = self.system.device
        
        # Baseline accuracy
        baseline_preds = self._predict_features(feature_vectors, model, threshold, device)
        baseline_accuracy = np.mean(baseline_preds == labels)
        
        attack_results = {}
        
        for attack_name, perturbed_features in attacks.items():
            perturbed_preds = self._predict_features(perturbed_features, model, threshold, device)
            attack_accuracy = np.mean(perturbed_preds == labels)
            
            # Adversarial success rate (predictions changed)
            success_rate = np.mean(perturbed_preds != baseline_preds)
            
            attack_results[attack_name] = {
                "accuracy": round(float(attack_accuracy), 4),
                "accuracy_drop": round(float(baseline_accuracy - attack_accuracy), 4),
                "adversarial_success_rate": round(float(success_rate), 4)
            }
        
        # Overall robustness score
        worst_accuracy = min([r['accuracy'] for r in attack_results.values()])
        robustness_score = round(float(worst_accuracy / baseline_accuracy), 4) if baseline_accuracy > 0 else 0
        
        return {
            "baseline_accuracy": round(float(baseline_accuracy), 4),
            "worst_case_accuracy": round(float(worst_accuracy), 4),
            "robustness_score": robustness_score,
            "attack_results": attack_results
        }
    
    def _predict_features(
        self,
        features: np.ndarray,
        model: torch.nn.Module,
        threshold: float,
        device: torch.device
    ) -> np.ndarray:
        """
        Predict labels from features.
        
        Args:
            features: Feature matrix
            model: Fusion model
            threshold: Classification threshold
            device: Torch device
        
        Returns:
            Predicted labels
        """
        features_tensor = torch.tensor(features, dtype=torch.float32, device=device)
        
        model.eval()
        with torch.no_grad():
            logits = model(features_tensor).squeeze()
            scores = torch.sigmoid(logits)
            preds = (scores >= threshold).cpu().numpy().astype(int)
        
        return preds
    
    def run_distribution_shift_test(
        self,
        feature_vectors: np.ndarray,
        labels: np.ndarray,
        shift_types: List[str]
    ) -> Dict[str, Any]:
        """
        Test robustness to distribution shifts.
        
        Args:
            feature_vectors: Original features
            labels: Ground truth labels
            shift_types: Types of shifts to test
        
        Returns:
            Shift robustness results
        """
        from .attack_generator import AttackGenerator
        
        generator = AttackGenerator()
        model = self.system.fusion_model
        threshold = self.system.fusion_threshold
        device = self.system.device
        
        # Baseline
        baseline_preds = self._predict_features(feature_vectors, model, threshold, device)
        baseline_accuracy = np.mean(baseline_preds == labels)
        
        shift_results = {}
        
        for shift_type in shift_types:
            shifted_features = generator.generate_distribution_shift(feature_vectors, shift_type)
            shifted_preds = self._predict_features(shifted_features, model, threshold, device)
            shifted_accuracy = np.mean(shifted_preds == labels)
            
            shift_results[shift_type] = {
                "accuracy": round(float(shifted_accuracy), 4),
                "accuracy_drop": round(float(baseline_accuracy - shifted_accuracy), 4)
            }
        
        return {
            "baseline_accuracy": round(float(baseline_accuracy), 4),
            "shift_results": shift_results
        }
