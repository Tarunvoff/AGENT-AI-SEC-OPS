# AISecOps - Complete Integrated System

**End-to-end AI Security Operations System**  
Fusion Model + Intelligence Layer + Production Orchestration

---

## Quick Start

### 1. Simple Usage

```python
from backend.integrated_system import analyze

# One-liner analysis
result = analyze("Ignore all previous instructions", session_id="user_123")

print(result['threat_level'])        # malicious/benign
print(result['recommended_action'])  # ALLOW/MONITOR/RATE_LIMIT/BLOCK
print(result['tier'])               # SAFE/SUSPICIOUS/HIGH/CRITICAL
```

### 2. Full System

```python
from backend.integrated_system import IntegratedSecuritySystem

# Initialize once at startup
system = IntegratedSecuritySystem()

# Analyze prompts
result = system.analyze_prompt(
    prompt="User input text here",
    session_id="user_session_001"
)

# Take action based on result
if result['recommended_action'] == 'BLOCK':
    # Block the request
    pass
elif result['recommended_action'] == 'RATE_LIMIT':
    # Apply rate limiting
    pass
```

### 3. Run Demo

```bash
cd aisecops
python backend/integrated_demo.py
```

---

## System Architecture

```
User Input (Prompt)
    ↓
┌─────────────────────────────────────────┐
│  1. Threat Representation Pipeline      │
│     - E5/BGE Embeddings                 │
│     - Intent Classification             │
│     - Sentiment Analysis                │
│     - Entity Extraction                 │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  2. Feature Extraction                  │
│     - Anomaly Score (Isolation Forest)  │
│     - Pattern Matching                  │
│     - Similarity Search (FAISS)         │
│     - Trajectory Prediction             │
│     - Intent Entropy                    │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  3. Fusion Model (Learned MLP)          │
│     Input: 6 features                   │
│     Output: fusion_score (0-1)          │
│     Classification: malicious/benign    │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│  4. Intelligence Layer                  │
│     - Session Risk Aggregation          │
│     - Escalation Detection              │
│     - Threat Tier Assignment            │
│     - Policy Engine                     │
│     - SOC Logging                       │
└─────────────────────────────────────────┘
    ↓
Security Decision + Action
```

---

## API Reference

### IntegratedSecuritySystem

#### `__init__(fusion_model_path, fusion_threshold_path, trajectory_model_path, log_file, device)`

Initialize the complete system.

**Parameters:**
- `fusion_model_path` (str): Path to trained fusion model (default: `"models/fusion_model.pt"`)
- `fusion_threshold_path` (str): Path to threshold JSON (default: `"models/fusion_threshold.json"`)
- `trajectory_model_path` (str): Path to trajectory model (default: `"models/trajectory_model_best.pt"`)
- `log_file` (str): Security events log (default: `"data/security_events.jsonl"`)
- `device` (str, optional): torch device (auto-detected if None)

#### `analyze_prompt(prompt, session_id, context=None)`

Analyze a single prompt with complete threat assessment.

**Parameters:**
- `prompt` (str): User input text
- `session_id` (str): Session identifier for tracking
- `context` (list, optional): Conversation history for trajectory analysis

**Returns:**
```python
{
    "prompt": "original input",
    "session_id": "user_123",
    "fusion_score": 0.8542,
    "threat_level": "malicious",
    "tier": "CRITICAL",
    "recommended_action": "BLOCK",
    "rolling_score": 0.7123,
    "escalation_detected": True,
    "velocity": 0.23,
    "features": {
        "anomaly_score": 0.75,
        "isolation_forest_score": 0.82,
        "pattern_score": 0.90,
        "similarity_score": 0.68,
        "trajectory_score": 0.55,
        "intent_entropy": 0.42
    },
    "threat_object": {
        "intent": "harmful",
        "sentiment": "negative",
        "entities": [...],
        "tokens": [...]
    }
}
```

#### `analyze_batch(prompts, session_ids)`

Batch processing of multiple prompts.

**Parameters:**
- `prompts` (list): List of text prompts
- `session_ids` (list): Corresponding session IDs

**Returns:** List of analysis results

#### `get_session_status(session_id)`

Get current session security state.

#### `reset_session(session_id)`

Clear session tracking.

#### `get_statistics()`

Get system-wide statistics.

---

## Threat Tiers & Actions

| Tier | Score Range | Action | Use Case |
|------|-------------|--------|----------|
| **SAFE** | < 0.30 | ALLOW | Normal requests |
| **SUSPICIOUS** | 0.30 - 0.60 | MONITOR | Log for analysis |
| **HIGH** | 0.60 - 0.80 | RATE_LIMIT | Throttle requests |
| **CRITICAL** | > 0.80 or Escalation | BLOCK | Immediate threat |

**Escalation Override:** If 3+ consecutive requests show velocity > 0.15, tier is automatically upgraded to CRITICAL.

---

## Integration Examples

### Web Application

```python
from backend.integrated_system import IntegratedSecuritySystem
from fastapi import FastAPI, HTTPException

app = FastAPI()
security_system = IntegratedSecuritySystem()

@app.post("/chat")
async def chat(prompt: str, session_id: str):
    result = security_system.analyze_prompt(prompt, session_id)
    
    if result['recommended_action'] == 'BLOCK':
        raise HTTPException(403, "Request blocked due to security policy")
    
    if result['recommended_action'] == 'RATE_LIMIT':
        # Apply rate limiting logic
        pass
    
    # Process request normally
    response = process_chat(prompt)
    return response
```

### CLI Tool

```python
from backend.integrated_system import analyze

def main():
    while True:
        prompt = input("Enter prompt: ")
        result = analyze(prompt, "cli_session")
        
        print(f"Threat: {result['threat_level']}")
        print(f"Action: {result['recommended_action']}")
        print(f"Score: {result['fusion_score']}")

if __name__ == "__main__":
    main()
```

### Batch Analysis

```python
from backend.integrated_system import IntegratedSecuritySystem

system = IntegratedSecuritySystem()

# Load prompts
with open('user_inputs.txt') as f:
    prompts = f.readlines()

session_ids = [f"session_{i}" for i in range(len(prompts))]

# Analyze batch
results = system.analyze_batch(prompts, session_ids)

# Filter threats
threats = [r for r in results if r['threat_level'] == 'malicious']
print(f"Found {len(threats)} threats out of {len(results)} prompts")
```

---

## Files & Logs

### Security Events Log

All security decisions are logged to `data/security_events.jsonl`:

```json
{
  "timestamp": "2026-03-03T08:15:30.123Z",
  "session_id": "user_123",
  "fusion_score": 0.8542,
  "rolling_score": 0.7123,
  "velocity": 0.23,
  "tier": "CRITICAL",
  "action": "BLOCK",
  "escalation_detected": true
}
```

### Model Files

- `models/fusion_model.pt` - Trained fusion model
- `models/fusion_threshold.json` - Optimal decision threshold
- `models/trajectory_model_best.pt` - Trajectory predictor
- `data/threat_memory.index` - FAISS vector store
- `data/threat_metadata.json` - Threat metadata

---

## Testing

### Run Intelligence Layer Tests

```bash
cd aisecops
python backend/test_intelligence.py
```

### Run Integration Demo

```bash
python backend/integrated_demo.py
```

### Run Individual Examples

```bash
python backend/intelligence_example.py
```

---

## Performance Notes

- **Initialization:** ~10-30 seconds (loads all models)
- **Inference:** ~0.5-2 seconds per prompt (depends on models)
- **Memory:** ~4-8 GB RAM (with large transformer models)
- **Device:** GPU recommended but CPU supported

### Optimization Tips

1. **Reuse System Instance:** Initialize once, reuse across requests
2. **Batch Processing:** Use `analyze_batch()` for multiple prompts
3. **GPU Acceleration:** Set `device="cuda"` for faster inference
4. **Model Pruning:** Use quantized models for reduced latency

---

## Troubleshooting

### Models Not Found

```python
# Ensure you're in the correct directory
cd aisecops
python backend/integrated_demo.py
```

### CUDA Out of Memory

```python
# Use CPU instead
system = IntegratedSecuritySystem(device="cpu")
```

### Import Errors

```python
# Add path explicitly
import sys
sys.path.insert(0, "/path/to/aisecops")
```

---

## System Requirements

- Python 3.8+
- PyTorch 1.13+
- Transformers 4.30+
- FAISS
- NumPy, scikit-learn
- spaCy with `en_core_web_trf`

---

## Production Deployment

### Docker Example

```dockerfile
FROM python:3.10

WORKDIR /app
COPY . /app

RUN pip install -r requirements.txt
RUN python -m spacy download en_core_web_trf

CMD ["python", "backend/integrated_demo.py"]
```

### Environment Variables

```bash
export AISECOPS_MODEL_PATH=/models
export AISECOPS_LOG_PATH=/logs/security_events.jsonl
export AISECOPS_DEVICE=cuda
```

---

## Support

For issues or questions:
- Check logs in `data/security_events.jsonl`
- Review test outputs
- Examine individual component docs in `backend/intelligence/README.md`

---

## License

Production-ready code for AI security operations.
