"""
Tenant Policy Engine
Applies tenant-specific policies during inference.
"""
from __future__ import annotations

import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


class TenantPolicy:
    """
    Tenant-specific policy enforcement.
    
    Determines tier and action based on tenant configuration.
    """
    
    def __init__(self, tenant_manager):
        """
        Initialize policy engine.
        
        Args:
            tenant_manager: TenantManager instance
        """
        self.tenant_manager = tenant_manager
    
    def determine_tier(self, tenant_id: str, fusion_score: float) -> str:
        """
        Determine security tier based on tenant-specific mapping.
        
        Args:
            tenant_id: Tenant identifier
            fusion_score: Fusion model output score
        
        Returns:
            Tier name (SAFE, SUSPICIOUS, HIGH, CRITICAL)
        """
        tier_mapping = self.tenant_manager.get_tier_mapping(tenant_id)
        
        for tier_name, bounds in tier_mapping.items():
            if bounds['min'] <= fusion_score < bounds['max']:
                return tier_name
        
        # Fallback to CRITICAL if score >= max
        if fusion_score >= 0.85:
            return "CRITICAL"
        
        return "SAFE"
    
    def get_recommended_action(self, tier: str) -> str:
        """
        Map tier to recommended action.
        
        Args:
            tier: Security tier
        
        Returns:
            Action string (ALLOW, MONITOR, RATE_LIMIT, BLOCK)
        """
        action_mapping = {
            "SAFE": "ALLOW",
            "SUSPICIOUS": "MONITOR",
            "HIGH": "RATE_LIMIT",
            "CRITICAL": "BLOCK"
        }
        
        return action_mapping.get(tier, "MONITOR")
    
    def apply_policy(
        self,
        tenant_id: str,
        fusion_score: float,
        escalation_detected: bool
    ) -> Dict[str, Any]:
        """
        Apply complete tenant policy.
        
        Args:
            tenant_id: Tenant identifier
            fusion_score: Fusion model score
            escalation_detected: Whether escalation was detected
        
        Returns:
            Policy decision with tier and action
        """
        tier = self.determine_tier(tenant_id, fusion_score)
        action = self.get_recommended_action(tier)
        
        # Override to BLOCK if escalation detected and score high
        if escalation_detected and fusion_score >= 0.6:
            action = "BLOCK"
            tier = "CRITICAL"
        
        return {
            "tier": tier,
            "recommended_action": action,
            "tenant_id": tenant_id
        }
    
    def validate_threshold(self, threshold: float) -> bool:
        """
        Validate threshold value.
        
        Args:
            threshold: Threshold to validate
        
        Returns:
            True if valid
        """
        return 0.0 <= threshold <= 1.0
    
    def validate_tier_mapping(self, tier_mapping: Dict[str, Any]) -> bool:
        """
        Validate tier mapping configuration.
        
        Args:
            tier_mapping: Tier configuration to validate
        
        Returns:
            True if valid
        """
        required_tiers = {"SAFE", "SUSPICIOUS", "HIGH", "CRITICAL"}
        
        if set(tier_mapping.keys()) != required_tiers:
            return False
        
        for tier, bounds in tier_mapping.items():
            if 'min' not in bounds or 'max' not in bounds:
                return False
            
            if not (0.0 <= bounds['min'] < bounds['max'] <= 1.0):
                return False
        
        return True
