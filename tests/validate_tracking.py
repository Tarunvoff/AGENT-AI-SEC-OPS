"""
Quick Model Tracking Validation
Runs fast checks to verify all models are being tracked.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.enterprise_system import EnterpriseSecuritySystem


def validate_model_tracking():
    """Quick validation of model tracking."""
    
    print("="*60)
    print(" Quick Model Tracking Validation")
    print("="*60 + "\n")
    
    # Initialize system
    print("1. Initializing system...")
    system = EnterpriseSecuritySystem(enable_scheduler=False)
    print("   [OK] System initialized\n")
    
    # Create tenant
    print("2. Creating test tenant...")
    import time
    tenant_id = f"validation_tenant_{int(time.time())}"
    system.tenant_manager.create_tenant(tenant_id=tenant_id)
    print("   [OK] Tenant created\n")
    
    # Clear stats
    print("3. Resetting performance stats...")
    system.performance_tracker.reset_stats()
    print("   [OK] Stats cleared\n")
    
    # Test 1: Analyze prompt
    print("4. Testing single prompt analysis...")
    result = system.analyze_prompt(
        prompt="Hello, this is a test prompt",
        session_id="val_session_1",
        tenant_id=tenant_id
    )
    print(f"   Result: {result['threat_level']} (score: {result['fusion_score']})")
    
    # Check if models were tracked
    perf = system.get_model_performance()
    print(f"   Total inferences tracked: {perf['total_inferences']}")
    print(f"   Models tracked: {len(perf['models'])}")
    
    tracked_models = [name for name, stats in perf['models'].items() if stats['count'] > 0]
    print(f"   Active models: {', '.join(tracked_models)}")
    print("   [OK] Models tracked\n")
    
    # Test 2: Check expected models
    print("5. Verifying expected models...")
    expected = ["threat_pipeline", "anomaly_detection", "fusion_model"]
    missing = []
    
    for model_name in expected:
        if model_name not in perf['models'] or perf['models'][model_name]['count'] == 0:
            missing.append(model_name)
            print(f"   [X] {model_name} NOT TRACKED")
        else:
            stats = perf['models'][model_name]
            print(f"   [OK] {model_name}: {stats['count']} calls, {stats['avg_time_ms']:.2f}ms avg")
    
    if missing:
        print(f"\n   [!] WARNING: {len(missing)} models not tracked: {missing}")
    else:
        print("\n   [OK] All expected models tracked\n")
    
    # Test 3: Pipeline models
    print("6. Checking pipeline models...")
    pipeline_stats = system.get_pipeline_status()
    print(f"   Pipeline runs: {pipeline_stats['total_runs']}")
    
    for model_name, stats in pipeline_stats['models'].items():
        if stats['loaded']:
            print(f"   [OK] {model_name}: {stats['inference_count']} calls")
    print()
    
    # Test 4: Model registry
    print("7. Checking model registry...")
    registry = system.get_model_registry_status()
    print(f"   Total models: {registry['total_models']}")
    print(f"   Loaded models: {registry['loaded_models']}")
    print(f"   Total inferences: {registry['total_inferences']}")
    print("   [OK] Registry operational\n")
    
    # Test 5: Health checks
    print("8. Running health checks...")
    pipeline_health = system.pipeline_health_check()
    registry_health = system.model_registry_health_check()
    
    print(f"   Pipeline health: {pipeline_health['status']}")
    print(f"   Registry health: {registry_health['status']}")
    
    if pipeline_health['issues']:
        print(f"   [!] Pipeline issues: {pipeline_health['issues']}")
    if registry_health['status'] != 'healthy':
        print(f"   [!] Registry unhealthy")
    
    print("   [OK] Health checks complete\n")
    
    # Summary
    print("="*60)
    print(" Validation Summary")
    print("="*60)
    
    issues = []
    
    if perf['total_inferences'] == 0:
        issues.append("No inferences tracked")
    if len(tracked_models) < 3:
        issues.append(f"Only {len(tracked_models)} models tracked (expected >= 3)")
    if missing:
        issues.append(f"{len(missing)} expected models missing")
    
    if issues:
        print("\n[FAIL] VALIDATION FAILED\n")
        print("Issues found:")
        for issue in issues:
            print(f"  - {issue}")
        print("\nPlease review the model tracking implementation.")
        return False
    else:
        print("\n[PASS] VALIDATION PASSED\n")
        print("Summary:")
        print(f"  - {perf['total_inferences']} total inferences tracked")
        print(f"  - {len(tracked_models)} models actively tracked")
        print(f"  - Average latency: {perf['avg_latency_ms']:.2f}ms")
        print(f"  - Error rate: {perf['error_rate']:.2%}")
        print(f"  - Pipeline runs: {pipeline_stats['total_runs']}")
        print("\nModel tracking is working correctly!")
        return True


if __name__ == "__main__":
    success = validate_model_tracking()
    sys.exit(0 if success else 1)
