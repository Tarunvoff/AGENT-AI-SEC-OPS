# AISecOps Model Integration - Quick Reference

## 🎯 Quick Commands

### Start System
```bash
# API Server
python backend/enterprise_api.py

# Demo (no API needed)
python examples/model_management_demo.py

# API Tests (API must be running)
./examples/model_api_tests.sh
```

---

## 📊 Key Endpoints

```bash
BASE_URL="http://localhost:8000"

# Model Registry
curl $BASE_URL/models/registry | jq '.'
curl $BASE_URL/models/registry/health | jq '.'
curl $BASE_URL/models/configs | jq '.'

# Pipeline
curl $BASE_URL/pipeline/status | jq '.'
curl $BASE_URL/pipeline/health | jq '.'

# Performance
curl $BASE_URL/performance | jq '.'
curl $BASE_URL/performance/alerts | jq '.'

# Hot-Reload
curl -X POST $BASE_URL/pipeline/reload \
  -H "Content-Type: application/json" \
  -d '{"model_name": "sentiment"}'
```

---

## 🔧 Python Quick Start

```python
from backend.enterprise_system import EnterpriseSecuritySystem

system = EnterpriseSecuritySystem()

# Analyze (uses all models)
result = system.analyze_prompt("text", "session", "tenant")

# Pipeline status
pipeline = system.get_pipeline_status()

# Performance
perf = system.get_model_performance()

# Health
health = system.pipeline_health_check()

# Hot-reload
system.reload_pipeline_model("sentiment")
```

---

## 📈 Tracked Models

| Model | Type | Size | Threshold |
|-------|------|------|-----------|
| E5 | Embedding | 768-dim | 500ms |
| BGE | Embedding | 768-dim | 500ms |
| Intent | Classification | BART-Large | 1000ms |
| Sentiment | Classification | RoBERTa | 500ms |
| Fusion | MLP | Custom | 100ms |
| Trajectory | Transformer | Custom | 200ms |
| Anomaly | IsolationForest | sklearn | 50ms |

---

## 🔥 Hot-Reload

**Supported Models:** e5, bge, intent, sentiment

```python
# Reload without restart
system.reload_pipeline_model("sentiment")
```

```bash
curl -X POST http://localhost:8000/pipeline/reload \
  -H "Content-Type: application/json" \
  -d '{"model_name": "sentiment"}'
```

---

## 📊 Performance Metrics

**Per Model:**
- Count (total inferences)
- Avg latency (ms)
- P50/P95/P99 latency
- Throughput (req/sec)
- Error rate

**Example Response:**
```json
{
  "embedding_e5": {
    "count": 1523,
    "avg_time_ms": 120.5,
    "p50_time_ms": 118.2,
    "p95_time_ms": 145.8,
    "p99_time_ms": 178.3,
    "throughput_per_sec": 8.3,
    "error_rate": 0.002
  }
}
```

---

## 🏥 Health Checks

```python
# Pipeline health
health = system.pipeline_health_check()
# {"status": "healthy", "issues": []}

# Registry health
health = system.model_registry_health_check()
# {"status": "healthy", "healthy_models": [...]}
```

```bash
curl http://localhost:8000/pipeline/health
curl http://localhost:8000/models/registry/health
```

---

## ⚠️ Performance Alerts

**Auto-generated when:**
- Latency > 2x threshold
- Error rate spikes

```python
# Get alerts
alerts = system.get_performance_alerts()
alerts = system.get_performance_alerts(severity="high")

# Clear alerts
system.clear_performance_alerts()
```

```bash
curl http://localhost:8000/performance/alerts
curl http://localhost:8000/performance/alerts?severity=high
curl -X POST http://localhost:8000/performance/alerts/clear
```

---

## 🔍 Inspection

```python
# Registry stats
registry = system.get_model_registry_status()
print(f"Loaded: {registry['loaded_models']}")
print(f"Total inferences: {registry['total_inferences']}")

# Pipeline stats
pipeline = system.get_pipeline_status()
print(f"Runs: {pipeline['total_runs']}")
print(f"Avg time: {pipeline['avg_time_ms']:.2f}ms")

# Model configs
configs = system.get_model_configs()
print(f"E5 model: {configs['e5']['model_id']}")
```

---

## 🎯 Pipeline Flow

```
User Prompt
    ↓
E5 Embedding (768-dim) ───> Tracked
    ↓
BGE Embedding (768-dim) ──> Tracked
    ↓
Intent Classification ────> Tracked
    ↓
Sentiment Analysis ───────> Tracked
    ↓
Entity Extraction (spaCy)
    ↓
ThreatObject
    ↓
Feature Extraction ───────> 6D vector
    ↓
Fusion Model ─────────────> Tracked
    ↓
Security Decision
```

---

## 📖 Documentation

- [MODEL_INTEGRATION.md](MODEL_INTEGRATION.md) - Complete guide (520 lines)
- [MODEL_INTEGRATION_SUMMARY.md](MODEL_INTEGRATION_SUMMARY.md) - Summary
- [ENTERPRISE_BACKEND.md](ENTERPRISE_BACKEND.md) - Enterprise features
- [INTEGRATED_SYSTEM.md](INTEGRATED_SYSTEM.md) - System architecture

---

## 🧪 Testing

```bash
# Full demo (standalone)
python examples/model_management_demo.py

# API tests (API must be running)
./examples/model_api_tests.sh

# Python client
python examples/api_client.py
```

---

## 💡 Common Tasks

### Check if models are loaded
```python
registry = system.get_model_registry_status()
print(f"Loaded: {registry['loaded_models']}/{registry['total_models']}")
```

### Find slow models
```python
perf = system.get_model_performance()
print(f"Slowest: {perf['slowest_model']} ({perf['slowest_model_latency_ms']:.2f}ms)")
```

### Monitor error rates
```python
perf = system.get_model_performance()
print(f"Error rate: {perf['error_rate']:.2%}")
```

### Check recent performance
```python
pipeline = system.get_pipeline_status()
models = pipeline['models']
for name, stats in models.items():
    if stats['loaded']:
        print(f"{name}: {stats['avg_time_ms']:.2f}ms")
```

---

## 🚨 Troubleshooting

### Model not loaded
```python
health = system.model_registry_health_check()
for model_info in health['unhealthy_models']:
    print(f"{model_info['model_type']}: {model_info['reason']}")
```

### High latency
```python
alerts = system.get_performance_alerts(severity="high")
for alert in alerts:
    print(f"{alert['model']}: {alert['message']}")
```

### Pipeline issues
```python
health = system.pipeline_health_check()
if health['status'] != 'healthy':
    print(f"Issues: {health['issues']}")
```

---

## 📊 Production Monitoring

**Key Metrics to Track:**
1. P95 latency per model
2. Throughput (req/sec)
3. Error rate < 1%
4. All models "healthy" status
5. No critical alerts

**Dashboard Queries:**
```python
# Every 5 minutes
perf = system.get_model_performance()
health = system.pipeline_health_check()
alerts = system.get_performance_alerts()

# Log to monitoring
log_metric("avg_latency_ms", perf['avg_latency_ms'])
log_metric("error_rate", perf['error_rate'])
log_metric("pipeline_health", health['status'])
log_metric("alert_count", len(alerts))
```

---

## 🎉 Quick Win Examples

### 1. Model Status Dashboard
```python
registry = system.get_model_registry_status()
for model in registry['models']:
    status = "✓" if model['status'] == "loaded" else "✗"
    print(f"{status} {model['model_type']}: {model['inference_count']} inferences")
```

### 2. Performance Report
```python
perf = system.get_model_performance()
print(f"Total: {perf['total_inferences']} inferences")
print(f"Avg: {perf['avg_latency_ms']:.2f}ms")
print(f"Errors: {perf['error_rate']:.2%}")
```

### 3. Health Summary
```python
pipeline_health = system.pipeline_health_check()
registry_health = system.model_registry_health_check()
print(f"Pipeline: {pipeline_health['status']}")
print(f"Registry: {registry_health['status']}")
```

---

**🚀 All models integrated and ready for production!**
