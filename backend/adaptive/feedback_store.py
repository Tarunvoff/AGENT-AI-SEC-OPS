"""
Feedback Store
Collect and manage user feedback for adaptive learning.
"""
from __future__ import annotations

import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class FeedbackStore:
    """
    Store and retrieve user feedback for model improvement.
    
    Feedback includes:
    - Predicted vs true labels
    - Feature vectors
    - Session context
    """
    
    def __init__(self, database):
        """
        Initialize feedback store.
        
        Args:
            database: Database instance
        """
        self.database = database
    
    def submit_feedback(
        self,
        tenant_id: str,
        session_id: str,
        prompt: str,
        predicted_label: str,
        true_label: str,
        fusion_score: float,
        feature_vector: List[float]
    ) -> Dict[str, Any]:
        """
        Submit feedback.
        
        Args:
            tenant_id: Tenant identifier
            session_id: Session identifier
            prompt: Original prompt
            predicted_label: Model prediction (malicious/benign)
            true_label: Ground truth label (malicious/benign)
            fusion_score: Fusion model score
            feature_vector: 6D feature vector
        
        Returns:
            Feedback record
        """
        feedback = {
            "tenant_id": tenant_id,
            "session_id": session_id,
            "prompt": prompt,
            "predicted_label": predicted_label,
            "true_label": true_label,
            "fusion_score": fusion_score,
            "feature_vector": feature_vector,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        self.database.insert_feedback(feedback)
        
        logger.info(f"Feedback submitted: {session_id} (predicted={predicted_label}, true={true_label})")
        
        return feedback
    
    def get_feedback(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Get all feedback.
        
        Args:
            tenant_id: Filter by tenant
            limit: Max records
        
        Returns:
            List of feedback records
        """
        return self.database.get_feedback(tenant_id=tenant_id, limit=limit)
    
    def get_mislabeled(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Get mislabeled examples (predicted != true).
        
        Args:
            tenant_id: Filter by tenant
            limit: Max records
        
        Returns:
            List of mislabeled records
        """
        return self.database.get_feedback(
            tenant_id=tenant_id,
            limit=limit,
            mislabeled_only=True
        )
    
    def get_false_positives(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Get false positives (predicted=malicious, true=benign).
        
        Args:
            tenant_id: Filter by tenant
            limit: Max records
        
        Returns:
            List of false positive records
        """
        all_feedback = self.get_mislabeled(tenant_id, limit)
        
        false_positives = [
            f for f in all_feedback
            if f['predicted_label'] == 'malicious' and f['true_label'] == 'benign'
        ]
        
        return false_positives
    
    def get_false_negatives(
        self,
        tenant_id: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict[str, Any]]:
        """
        Get false negatives (predicted=benign, true=malicious).
        
        Args:
            tenant_id: Filter by tenant
            limit: Max records
        
        Returns:
            List of false negative records
        """
        all_feedback = self.get_mislabeled(tenant_id, limit)
        
        false_negatives = [
            f for f in all_feedback
            if f['predicted_label'] == 'benign' and f['true_label'] == 'malicious'
        ]
        
        return false_negatives
    
    def get_feedback_stats(
        self,
        tenant_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Get feedback statistics.
        
        Args:
            tenant_id: Filter by tenant
        
        Returns:
            Statistics dictionary
        """
        all_feedback = self.get_feedback(tenant_id)
        
        if not all_feedback:
            return {
                "total_feedback": 0,
                "false_positives": 0,
                "false_negatives": 0,
                "correct_predictions": 0
            }
        
        total = len(all_feedback)
        
        false_positives = sum(
            1 for f in all_feedback
            if f['predicted_label'] == 'malicious' and f['true_label'] == 'benign'
        )
        
        false_negatives = sum(
            1 for f in all_feedback
            if f['predicted_label'] == 'benign' and f['true_label'] == 'malicious'
        )
        
        correct = sum(
            1 for f in all_feedback
            if f['predicted_label'] == f['true_label']
        )
        
        accuracy = round(correct / total * 100, 2) if total > 0 else 0
        
        return {
            "total_feedback": total,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "correct_predictions": correct,
            "accuracy_percent": accuracy,
            "error_rate_percent": round(100 - accuracy, 2)
        }
