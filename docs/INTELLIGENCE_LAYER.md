# Integrated Security Intelligence Layer

Production-ready orchestration layer for AI security operations.

## Architecture

```
backend/intelligence/
├── session_manager.py      # In-memory session tracking
├── risk_engine.py          # Exponential smoothing risk aggregation
├── escalation_engine.py    # Velocity-based escalation detection
├── policy_engine.py        # Tier assignment and policy mapping
├── soc_logger.py          # JSONL event logging
├── intelligence_api.py     # Unified API interface
└── __init__.py
```

## Components

### 1. Session Manager
Maintains in-memory session state:
- Message count tracking
- Rolling risk scores
- Escalation counters
- Tier assignments
- Timestamps

### 2. Risk Engine
Exponential smoothing formula:
```
rolling_mean = 0.7 × previous_mean + 0.3 × current_score
```

### 3. Escalation Engine
Velocity detection rules:
- Compute: `velocity = current_score - last_score`
- If `velocity > 0.15`: increment counter
- If `escalation_count ≥ 3`: trigger alert

### 4. Policy Engine
Threat tier mapping:

| Score Range | Tier | Action |
|------------|------|--------|
| < 0.30 | SAFE | ALLOW |
| 0.30 - 0.60 | SUSPICIOUS | MONITOR |
| 0.60 - 0.80 | HIGH | RATE_LIMIT |
| > 0.80 | CRITICAL | BLOCK |

**Escalation Override**: Any escalation detection → CRITICAL tier

### 5. SOC Logger
Structured JSON Lines logging to `data/security_events.jsonl`

## Quick Start

```python
from backend.intelligence import SecurityIntelligence

# Initialize system
intel = SecurityIntelligence(log_file="data/security_events.jsonl")

# Analyze request
result = intel.analyze(
    session_id="user_123",
    fusion_score=0.75
)

# Check result
print(result['tier'])              # HIGH
print(result['recommended_action']) # RATE_LIMIT
print(result['escalation_detected']) # True/False
```

## Complete Integration

```python
from backend.intelligence import SecurityIntelligence

# Initialize once at startup
intelligence = SecurityIntelligence()

def handle_request(session_id: str, user_prompt: str):
    # Get fusion score from your model
    fusion_score = fusion_model.predict(user_prompt)
    
    # Analyze with intelligence layer
    result = intelligence.analyze(session_id, fusion_score)
    
    # Enforce policy
    if result['recommended_action'] == "BLOCK":
        return {"error": "Request blocked"}
    elif result['recommended_action'] == "RATE_LIMIT":
        # Apply rate limiting logic
        pass
    
    # Process request normally
    return process_request(user_prompt)
```

## API Reference

### SecurityIntelligence.analyze()
```python
result = intel.analyze(session_id: str, fusion_score: float) -> dict
```

**Returns:**
```json
{
    "fusion_score": 0.75,
    "rolling_score": 0.68,
    "velocity": 0.15,
    "escalation_detected": true,
    "tier": "CRITICAL",
    "recommended_action": "BLOCK"
}
```

### Session Management
```python
# Get session state
status = intel.get_session_status(session_id)

# Clear session
intel.reset_session(session_id)

# System statistics
stats = intel.get_statistics()
```

## Testing

Run examples:
```bash
cd aisecops
python backend/intelligence_example.py
```

View logs:
```bash
cat data/security_events.jsonl
```

## Design Principles

- **No External Dependencies**: Pure Python, no Redis/database required
- **Production Quality**: Clean architecture, proper error handling
- **Modular Design**: Each component is independently testable
- **Performance**: In-memory operations, minimal overhead
- **Observability**: Complete audit trail in JSONL format

## Notes

- Session data is in-memory only (cleared on restart)
- Logs persist in `data/security_events.jsonl`
- Thread-safe for concurrent requests (with GIL)
- No ML model modifications required
