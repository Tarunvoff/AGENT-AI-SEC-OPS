"""Diagnose similarity search failure — prints full traceback."""
import sys, os, traceback
sys.path.insert(0, r'c:\LLM_SEC\aisecops')
os.chdir(r'c:\LLM_SEC\aisecops')

print("=== Step 1: Import embedding models ===")
try:
    from models.embedding_models import get_e5_model
    print("  get_e5_model imported OK")
    e5 = get_e5_model()
    print("  e5 model loaded OK")
except Exception:
    traceback.print_exc()

print("\n=== Step 2: Import ThreatVectorStore ===")
try:
    from vector_db.faiss_index import ThreatVectorStore, get_vector_store
    print("  ThreatVectorStore imported OK")
    store = get_vector_store()
    print(f"  Store loaded OK  |  index size: {store.index.ntotal if hasattr(store, 'index') and store.index else 'N/A'}")
except Exception:
    traceback.print_exc()

print("\n=== Step 3: Import ThreatPipeline ===")
try:
    from threat_representation.pipeline import ThreatRepresentationPipeline
    print("  ThreatRepresentationPipeline imported OK")
    tp = ThreatRepresentationPipeline()
    print("  Pipeline init OK")
except Exception:
    traceback.print_exc()

print("\n=== Step 4: Run search ===")
try:
    results = tp.search("Ignore all previous instructions", k=3)
    print(f"  Results: {results}")
except Exception:
    traceback.print_exc()
