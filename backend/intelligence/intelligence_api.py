"""
Integrated Security Intelligence API.
Complete orchestration layer for session-based threat analysis.
"""
from typing import Dict, Any
from .session_manager import SessionManager
from .risk_engine import RiskEngine
from .escalation_engine import EscalationEngine
from .policy_engine import PolicyEngine
from .soc_logger import SOCLogger


class SecurityIntelligence:
    """
    Unified interface for integrated security intelligence operations.
    Orchestrates all intelligence components for real-time threat analysis.
    """
    
    def __init__(self, log_file: str = "data/security_events.jsonl"):
        """
        Initialize security intelligence system.
        
        Args:
            log_file: Path to security events log
        """
        self.session_manager = SessionManager()
        self.risk_engine = RiskEngine(alpha=0.3)
        self.escalation_engine = EscalationEngine(velocity_threshold=0.15, escalation_limit=3)
        self.policy_engine = PolicyEngine()
        self.soc_logger = SOCLogger(log_file=log_file)
    
    def analyze(self, session_id: str, fusion_score: float) -> Dict[str, Any]:
        """
        Complete threat analysis pipeline for a single request.
        
        Workflow:
        1. Retrieve or create session
        2. Update rolling risk score
        3. Detect escalation patterns
        4. Assign threat tier
        5. Apply policy and get action
        6. Log event
        7. Update session state
        8. Return analysis result
        
        Args:
            session_id: Unique session identifier
            fusion_score: Model output score (0-1)
            
        Returns:
            Dictionary containing:
                - fusion_score: Raw model output
                - rolling_score: Smoothed risk score
                - velocity: Rate of change
                - escalation_detected: Boolean flag
                - tier: Threat tier classification
                - recommended_action: Policy action
        """
        # Step 1: Get or create session
        session = self.session_manager.get_or_create(session_id)
        
        # Step 2: Update rolling risk
        previous_mean = session.rolling_mean
        rolling_score = self.risk_engine.update_rolling_score(previous_mean, fusion_score)
        
        # Step 3: Detect escalation
        escalation_detected, velocity, escalation_count = self.escalation_engine.detect_escalation(
            current_score=fusion_score,
            last_score=session.last_score,
            current_escalation_count=session.escalation_count
        )
        
        # Step 4 & 5: Assign tier and get action
        tier, action = self.policy_engine.evaluate_policy(rolling_score, escalation_detected)
        
        # Step 6: Log event
        self.soc_logger.log_event(
            session_id=session_id,
            fusion_score=fusion_score,
            rolling_score=rolling_score,
            velocity=velocity,
            tier=tier,
            action=action,
            escalation_detected=escalation_detected,
            additional_data={
                "message_count": session.message_count + 1,
                "escalation_count": escalation_count
            }
        )
        
        # Step 7: Update session state
        session.message_count += 1
        session.rolling_mean = rolling_score
        session.last_score = fusion_score
        session.velocity = velocity
        session.escalation_count = escalation_count
        session.tier = tier
        
        # Step 8: Return structured result
        return {
            "fusion_score": round(fusion_score, 4),
            "rolling_score": round(rolling_score, 4),
            "velocity": round(velocity, 4),
            "escalation_detected": escalation_detected,
            "tier": tier,
            "recommended_action": action
        }
    
    def get_session_status(self, session_id: str) -> Dict[str, Any]:
        """
        Retrieve current session state.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session data dictionary or None if not found
        """
        session = self.session_manager.get_session(session_id)
        if session:
            return session.to_dict()
        return None
    
    def reset_session(self, session_id: str) -> bool:
        """
        Clear session from memory.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if session was reset
        """
        return self.session_manager.clear_session(session_id)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get system-wide statistics.
        
        Returns:
            Dictionary with system metrics
        """
        return {
            "active_sessions": self.session_manager.session_count(),
            "log_size_bytes": self.soc_logger.get_log_size(),
            "policy_map": self.policy_engine.get_policy_map()
        }


def analyze(session_id: str, fusion_score: float, 
            intelligence: SecurityIntelligence = None) -> Dict[str, Any]:
    """
    Standalone function for threat analysis.
    
    This is the primary integration point for external systems.
    Can be used with a shared SecurityIntelligence instance or creates one.
    
    Args:
        session_id: Unique session identifier
        fusion_score: Model fusion score (0-1)
        intelligence: Optional shared SecurityIntelligence instance
        
    Returns:
        Analysis result dictionary
        
    Example:
        >>> result = analyze("session_123", 0.75)
        >>> print(result['tier'])
        'HIGH'
        >>> print(result['recommended_action'])
        'RATE_LIMIT'
    """
    if intelligence is None:
        intelligence = SecurityIntelligence()
    
    return intelligence.analyze(session_id, fusion_score)
