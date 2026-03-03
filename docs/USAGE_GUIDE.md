# AISecOps Enterprise Backend - Quick Start Guide

## 🚀 Start the Server

```bash
cd c:\LLM_SEC\aisecops
uvicorn backend.enterprise_api:app --reload --port 8000
```

The server will start at: `http://localhost:8000`

## 📚 Interactive Documentation

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🎯 Quick Demo

Run the comprehensive demo script:

```bash
# In a NEW terminal (keep server running)
cd c:\LLM_SEC\aisecops
python demo_api.py
```

## 🔑 Key API Endpoints

### Core Analysis
- `POST /analyze` - Analyze a prompt for threats
- `POST /sessions/{tenant_id}/{session_id}/analyze` - Session-based analysis

### Tenant Management  
- `POST /tenants` - Create new tenant
- `GET /tenants/{tenant_id}` - Get tenant info
- `PATCH /tenants/{tenant_id}` - Update tenant settings
- `GET /tenants/{tenant_id}/activity` - View tenant activity

### Performance Monitoring
- `GET /performance` - Overall system performance
- `GET /performance/alerts` - Performance alerts
- `GET /models/registry` - Model registry status
- `GET /pipeline/status` - Pipeline status
- `GET /pipeline/health` - Pipeline health check

### Session Analytics
- `GET /sessions/{tenant_id}/{session_id}/analytics` - Session analytics
- `GET /sessions/{tenant_id}/{session_id}/history` - Session history

### Feedback & Learning
- `POST /feedback` - Submit feedback for model improvement
- `POST /feedback/batch` - Batch feedback submission
- `POST /retrain` - Trigger model retraining

### Red Team Testing
- `POST /redteam/run` - Run adversarial tests
- `GET /redteam/reports` - Get test reports

### Observability
- `GET /drift/status` - Check for model drift
- `GET /drift/report` - Get drift analysis report

## 💡 LLM Integration Example

### Python Integration

```python
import requests

def protect_llm_input(user_prompt: str, session_id: str) -> tuple[bool, str, dict]:
    """
    Check if a prompt is safe before sending to LLM.
    
    Returns:
        (is_safe, message, details)
    """
    response = requests.post(
        'http://localhost:8000/analyze',
        json={
            'prompt': user_prompt,
            'session_id': session_id,
            'tenant_id': 'my_app'
        }
    )
    
    if response.status_code != 200:
        return False, "Error checking prompt", {}
    
    result = response.json()
    
    # Check recommended action
    action = result['recommended_action']
    
    if action == 'BLOCK':
        return False, "⛔ Prompt blocked: Detected malicious intent", result
    elif action == 'RATE_LIMIT':
        return False, "⏱️ Rate limit exceeded: Too many suspicious requests", result
    elif action == 'MONITOR':
        return True, "⚠️ Prompt allowed but flagged for review", result
    else:  # ALLOW
        return True, "✅ Prompt is safe", result

# Example usage
safe, message, details = protect_llm_input(
    "What is machine learning?",
    "user_session_123"
)

if safe:
    # Send to your LLM
    llm_response = your_llm.generate(user_prompt)
else:
    # Return security message
    print(f"Security check failed: {message}")
    print(f"Threat level: {details.get('threat_level')}")
    print(f"Score: {details.get('fusion_score'):.4f}")
```

### JavaScript/Node.js Integration

```javascript
async function protectLLMInput(userPrompt, sessionId) {
    const response = await fetch('http://localhost:8000/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            prompt: userPrompt,
            session_id: sessionId,
            tenant_id: 'my_app'
        })
    });
    
    const result = await response.json();
    
    if (result.recommended_action === 'BLOCK') {
        throw new Error('Prompt blocked: Malicious intent detected');
    }
    
    return {
        safe: result.recommended_action === 'ALLOW',
        threatLevel: result.threat_level,
        score: result.fusion_score,
        action: result.recommended_action
    };
}

// Usage
try {
    const check = await protectLLMInput(userInput, sessionId);
    if (check.safe) {
        // Send to LLM
        const response = await yourLLM.generate(userInput);
    }
} catch (error) {
    console.error('Security check failed:', error);
}
```

## 🎭 Example API Calls

### 1. Create Tenant
```bash
curl -X POST "http://localhost:8000/tenants" \
  -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "my_company",
    "custom_threshold": 0.65
  }'
```

### 2. Analyze Prompt
```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the weather today?",
    "session_id": "session_123",
    "tenant_id": "my_company"
  }'
```

### 3. Check Performance
```bash
curl "http://localhost:8000/performance"
```

### 4. Get Model Registry Status
```bash
curl "http://localhost:8000/models/registry"
```

## 📊 What Gets Tracked

The system automatically tracks:
- ✅ **Every model inference** (latency, success/failure)
- ✅ **Performance metrics** (P50, P95, P99 latencies)
- ✅ **Threat detections** (by severity and type)
- ✅ **Session behavior** (escalation patterns)
- ✅ **Model health** (drift, degradation)
- ✅ **Tenant usage** (request patterns, rate limits)

## 🔍 Monitoring Dashboard Data

All these endpoints provide real-time data for dashboards:

```python
# Get all metrics for dashboard
import requests

def get_dashboard_data():
    base = "http://localhost:8000"
    
    return {
        "performance": requests.get(f"{base}/performance").json(),
        "models": requests.get(f"{base}/models/registry").json(),
        "pipeline": requests.get(f"{base}/pipeline/status").json(),
        "health": requests.get(f"{base}/pipeline/health").json(),
        "alerts": requests.get(f"{base}/performance/alerts").json(),
        "drift": requests.get(f"{base}/drift/status").json()
    }

# Update dashboard every 5 seconds
dashboard_data = get_dashboard_data()
```

## 🛡️ Security Tiers

The system classifies threats into 4 tiers:

- **SAFE** (score < 0.3): Normal operation, no restrictions
- **SUSPICIOUS** (0.3-0.6): Monitor closely, log activity
- **HIGH** (0.6-0.8): Rate limit, require review
- **CRITICAL** (> 0.8): Block immediately

## 📈 Performance Baselines

Typical response times:
- **E5/BGE Embedding**: 50-200ms (first call includes model loading)
- **Anomaly Detection**: 5-50ms
- **Fusion Model**: 1-5ms
- **Total Analysis**: 100-300ms per prompt

## 🔄 Continuous Learning

The system supports online learning:

1. **Collect Feedback**: Users correct false positives/negatives
2. **Build Dataset**: System aggregates feedback  
3. **Retrain**: Trigger retraining when enough data collected
4. **Deploy**: Activate new model version
5. **Monitor**: Track improvement in metrics

## 🧪 Testing & Validation

Run comprehensive tests:

```bash
# Validate model tracking
python tests\validate_tracking.py

# Run full test suite
python -m pytest tests\test_model_tracking.py -v

# Quick system test
python tests\quick_test.py
```

## 📝 Next Steps

1. **Start the server** (see above)
2. **Run the demo** to see all features
3. **Integrate with your LLM** using the examples
4. **Monitor performance** via the metrics endpoints
5. **Submit feedback** to improve the models
6. **Run red team tests** to validate security

## 🆘 Troubleshooting

**Server won't start:**
- Check if port 8000 is available: `netstat -ano | findstr :8000`
- Try a different port: `uvicorn backend.enterprise_api:app --port 8001`

**Models not loading:**
- Check CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`
- Use CPU mode if needed (automatic fallback)

**High memory usage:**
- Models are loaded in memory (~2GB per model)
- Close and restart server to free memory

**APScheduler error:**
- Install: `pip install APScheduler`
- Or run with scheduler disabled (handled automatically)

## 📞 Support

For issues or questions:
- Check `/health` endpoint for system status
- View `/docs` for full API documentation
- Check logs for detailed error messages
