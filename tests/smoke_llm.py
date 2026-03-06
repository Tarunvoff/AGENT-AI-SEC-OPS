"""Quick smoke test for the backend.llm layer (no running Ollama required)."""
import sys
sys.path.insert(0, ".")

from backend.llm import LLMManager, get_llm_manager

# 1. Manager instantiation
mgr = LLMManager(enabled=True)
print("OK  LLMManager created")

# 2. Health check returns a dict even when Ollama is down
health = mgr.check_health()
assert isinstance(health, dict)
connected = health.get("connected", False)
print(f"OK  health_check returned dict  connected={connected}")

# 3. CRITICAL tier is gated before any network call
resp = mgr.generate_response(
    "test",
    analysis={"tier": "CRITICAL", "recommended_action": "BLOCK"},
)
assert resp.generated is False, f"Expected generated=False, got {resp.generated}"
assert resp.skipped_reason and "blocked" in resp.skipped_reason
print(f"OK  CRITICAL tier gated correctly  skipped_reason={resp.skipped_reason}")

# 4. Disabled manager never calls network
mgr2 = LLMManager(enabled=False)
resp2 = mgr2.generate_response("hello")
assert resp2.generated is False
assert resp2.skipped_reason == "llm_disabled"
print(f"OK  Disabled LLM returns fallback  generated={resp2.generated}")

# 5. Singleton semantics
m1 = get_llm_manager()
m2 = get_llm_manager()
assert m1 is m2
print("OK  get_llm_manager() singleton works")

# 6. SAFE tier with Ollama unavailable → graceful OllamaConnectionError fallback
resp3 = mgr.generate_response(
    "What is the capital of France?",
    analysis={"tier": "SAFE", "recommended_action": "ALLOW"},
)
# Either actually generated (if Ollama running) or gracefully fell back
print(f"OK  SAFE tier response  generated={resp3.generated}  reason={resp3.skipped_reason}")
if resp3.generated:
    print(f"    content[:80]: {resp3.content[:80]}")

print()
print("All LLM smoke tests passed.")
