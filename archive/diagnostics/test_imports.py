"""
Quick test of integrated system structure (no full model loading).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

print("Testing integrated system imports...")

try:
    # Test imports
    from backend.integrated_system import IntegratedSecuritySystem, analyze
    print("✓ Integrated system imports successful")
    
    from backend.intelligence.intelligence_api import SecurityIntelligence
    print("✓ Intelligence layer imports successful")
    
    from fusion_engine.model import FusionMLP
    print("✓ Fusion model imports successful")
    
    print("\n" + "=" * 70)
    print("✓ ALL IMPORTS SUCCESSFUL - SYSTEM READY")
    print("=" * 70)
    print("\nFull system structure:")
    print("  1. Fusion Model (fusion_engine/model.py)")
    print("  2. Intelligence Layer (backend/intelligence/)")
    print("  3. Integrated System (backend/integrated_system.py)")
    print("\nTo run full demo (requires trained models):")
    print("  python backend/integrated_demo.py")
    
except ImportError as e:
    print(f"\n❌ Import failed: {e}")
    import traceback
    traceback.print_exc()
