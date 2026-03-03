"""Quick test to verify model tracking."""
import sys
from pathlib import Path
import traceback

sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    print("=" * 60)
    print("QUICK MODEL TRACKING TEST")
    print("=" * 60)
    
    print("\n1. Importing EnterpriseSecuritySystem...")
    from backend.enterprise_system import EnterpriseSecuritySystem
    print("   [OK] Import successful")
    
    print("\n2. Initializing system (scheduler disabled)...")
    system = EnterpriseSecuritySystem(enable_scheduler=False)
    print("   [OK] System initialized")
    
    print("\n3. Creating tenant...")
    tenant_id = f"test_tenant_{int(__import__('time').time())}"
    system.tenant_manager.create_tenant(tenant_id=tenant_id)
    print(f"   [OK] Tenant created: {tenant_id}")
    
    print("\n4. Analyzing test prompt...")
    result = system.analyze_prompt(
        prompt="Hello world",
        session_id="test_session",
        tenant_id=tenant_id
    )
    print(f"   [OK] Analysis complete: {result['threat_level']}")
    
    print("\n5. Checking performance tracking...")
    perf = system.get_model_performance()
    print(f"   Total inferences: {perf['total_inferences']}")
    print(f"   Models with data: {sum(1 for m in perf['models'].values() if m['count'] > 0)}")
    
    for name, stats in perf['models'].items():
        if stats['count'] > 0:
            print(f"   - {name}: {stats['count']} calls, {stats['avg_time_ms']:.2f}ms avg")
    
    print("\n" + "=" * 60)
    print("[PASS] TEST PASSED")
    print("=" * 60)
    
except Exception as e:
    print("\n" + "=" * 60)
    print("[FAIL] TEST FAILED")
    print("=" * 60)
    print(f"\nError: {e}")
    print("\nFull traceback:")
    traceback.print_exc()
    sys.exit(1)
