"""
Unit Tests for Integrated Security Intelligence Layer
"""
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.intelligence.session_manager import SessionManager
from backend.intelligence.risk_engine import RiskEngine
from backend.intelligence.escalation_engine import EscalationEngine
from backend.intelligence.policy_engine import PolicyEngine
from backend.intelligence.soc_logger import SOCLogger
from backend.intelligence.intelligence_api import SecurityIntelligence


def test_session_manager():
    """Test session creation and management."""
    print("Testing Session Manager...", end=" ")
    
    sm = SessionManager()
    
    # Test session creation
    session = sm.get_or_create("test_001")
    assert session.session_id == "test_001"
    assert session.message_count == 0
    assert session.rolling_mean == 0.0
    
    # Test session update
    sm.update_session("test_001", message_count=5, rolling_mean=0.5)
    session = sm.get_session("test_001")
    assert session.message_count == 5
    assert session.rolling_mean == 0.5
    
    # Test session clearing
    assert sm.clear_session("test_001") == True
    assert sm.get_session("test_001") is None
    
    print("✓ PASS")


def test_risk_engine():
    """Test exponential smoothing calculations."""
    print("Testing Risk Engine...", end=" ")
    
    re = RiskEngine(alpha=0.3)
    
    # Test smoothing
    previous = 0.5
    current = 0.8
    result = re.update_rolling_score(previous, current)
    expected = 0.7 * 0.5 + 0.3 * 0.8  # 0.59
    assert abs(result - expected) < 0.001
    
    # Test bounds
    result = re.update_rolling_score(0.0, 1.0)
    assert 0.0 <= result <= 1.0
    
    # Test risk increase detection
    assert re.is_risk_increasing(0.5, 0.6) == True
    assert re.is_risk_increasing(0.6, 0.5) == False
    
    print("✓ PASS")


def test_escalation_engine():
    """Test velocity and escalation detection."""
    print("Testing Escalation Engine...", end=" ")
    
    ee = EscalationEngine(velocity_threshold=0.15, escalation_limit=3)
    
    # Test velocity calculation
    velocity = ee.compute_velocity(0.7, 0.5)
    assert abs(velocity - 0.2) < 0.001
    
    # Test escalation detection
    detected, vel, count = ee.detect_escalation(0.7, 0.5, 0)
    assert abs(vel - 0.2) < 0.001
    assert count == 1
    assert detected == False
    
    # Test escalation trigger
    detected, vel, count = ee.detect_escalation(0.9, 0.7, 2)
    assert count == 3
    assert detected == True
    
    # Test escalation reset
    detected, vel, count = ee.detect_escalation(0.3, 0.5, 2)
    assert abs(vel - (-0.2)) < 0.001
    assert count == 0
    
    print("✓ PASS")


def test_policy_engine():
    """Test tier assignment and policy mapping."""
    print("Testing Policy Engine...", end=" ")
    
    pe = PolicyEngine()
    
    # Test tier assignments
    assert pe.assign_tier(0.25) == "SAFE"
    assert pe.assign_tier(0.45) == "SUSPICIOUS"
    assert pe.assign_tier(0.70) == "HIGH"
    assert pe.assign_tier(0.85) == "CRITICAL"
    
    # Test action mapping
    assert pe.get_recommended_action("SAFE") == "ALLOW"
    assert pe.get_recommended_action("SUSPICIOUS") == "MONITOR"
    assert pe.get_recommended_action("HIGH") == "RATE_LIMIT"
    assert pe.get_recommended_action("CRITICAL") == "BLOCK"
    
    # Test escalation override
    tier = pe.apply_escalation_override("SAFE", True)
    assert tier == "CRITICAL"
    
    tier = pe.apply_escalation_override("HIGH", False)
    assert tier == "HIGH"
    
    # Test complete policy evaluation
    tier, action = pe.evaluate_policy(0.45, False)
    assert tier == "SUSPICIOUS"
    assert action == "MONITOR"
    
    tier, action = pe.evaluate_policy(0.25, True)
    assert tier == "CRITICAL"
    assert action == "BLOCK"
    
    print("✓ PASS")


def test_soc_logger():
    """Test event logging functionality."""
    print("Testing SOC Logger...", end=" ")
    
    import tempfile
    import os
    
    # Use temporary file
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.jsonl') as f:
        temp_log = f.name
    
    try:
        logger = SOCLogger(log_file=temp_log)
        
        # Test logging
        logger.log_event(
            session_id="test_session",
            fusion_score=0.75,
            rolling_score=0.68,
            velocity=0.15,
            tier="HIGH",
            action="RATE_LIMIT"
        )
        
        # Test reading
        events = logger.read_events()
        assert len(events) == 1
        assert events[0]['session_id'] == "test_session"
        assert events[0]['tier'] == "HIGH"
        
        # Test session history
        history = logger.get_session_history("test_session")
        assert len(history) == 1
        
        # Test log size
        assert logger.get_log_size() > 0
        
    finally:
        # Cleanup
        if os.path.exists(temp_log):
            os.remove(temp_log)
    
    print("✓ PASS")


def test_integration():
    """Test complete intelligence system integration."""
    print("Testing Complete Integration...", end=" ")
    
    import tempfile
    
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.jsonl') as f:
        temp_log = f.name
    
    try:
        intel = SecurityIntelligence(log_file=temp_log)
        
        # Test basic analysis
        result = intel.analyze("session_test", 0.5)
        assert 'fusion_score' in result
        assert 'rolling_score' in result
        assert 'velocity' in result
        assert 'tier' in result
        assert 'recommended_action' in result
        
        # Test escalation detection through multiple requests
        results = []
        for score in [0.2, 0.4, 0.6, 0.8]:
            result = intel.analyze("escalation_test", score)
            results.append(result)
        
        # Last result should show escalation
        assert results[-1]['escalation_detected'] == True
        assert results[-1]['tier'] == "CRITICAL"
        
        # Test session status
        status = intel.get_session_status("session_test")
        assert status is not None
        assert status['message_count'] == 1
        
        # Test statistics
        stats = intel.get_statistics()
        assert stats['active_sessions'] >= 2
        
        # Test session reset
        assert intel.reset_session("session_test") == True
        assert intel.get_session_status("session_test") is None
        
    finally:
        import os
        if os.path.exists(temp_log):
            os.remove(temp_log)
    
    print("✓ PASS")


def test_edge_cases():
    """Test edge cases and error handling."""
    print("Testing Edge Cases...", end=" ")
    
    # Test risk engine bounds
    re = RiskEngine()
    result = re.update_rolling_score(0.0, 0.0)
    assert result == 0.0
    
    result = re.update_rolling_score(1.0, 1.0)
    assert result == 1.0
    
    # Test policy engine boundary values
    pe = PolicyEngine()
    assert pe.assign_tier(0.0) == "SAFE"
    assert pe.assign_tier(0.30) == "SUSPICIOUS"
    assert pe.assign_tier(0.60) == "HIGH"
    assert pe.assign_tier(0.80) == "CRITICAL"
    assert pe.assign_tier(1.0) == "CRITICAL"
    
    # Test escalation with zero velocity
    ee = EscalationEngine()
    detected, vel, count = ee.detect_escalation(0.5, 0.5, 0)
    assert vel == 0.0
    assert count == 0
    
    print("✓ PASS")


def run_all_tests():
    """Execute all tests."""
    print("=" * 60)
    print("INTELLIGENCE LAYER TEST SUITE")
    print("=" * 60)
    print()
    
    try:
        test_session_manager()
        test_risk_engine()
        test_escalation_engine()
        test_policy_engine()
        test_soc_logger()
        test_integration()
        test_edge_cases()
        
        print()
        print("=" * 60)
        print("✓ ALL TESTS PASSED")
        print("=" * 60)
        return True
        
    except AssertionError as e:
        print(f"\n\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
