# AISecOps - Complete Model Integration

## Overview

All AI models and the threat representation pipeline are now fully integrated into the enterprise backend with comprehensive management capabilities.

---

## Integrated Models

### 1. **Embedding Models**
- **E5 (intfloat/e5-base-v2)** - Text embeddings (768-dim)
- **BGE (BAAI/bge-base-en-v1.5)** - Text embeddings (768-dim)

### 2. **Classification Models**
- **Intent Model (facebook/bart-large-mnli)** - Zero-shot intent classification
- **Sentiment Model (cardiffnlp/twitter-roberta-base-sentiment)** - Sentiment analysis

### 3. **Security Models**
- **Fusion Model (MLP)** - Learned signal fusion (6D → fusion_score)
- **Trajectory Model (Transformer)** - Attack sequence prediction
- **Anomaly Detection (Isolation Forest)** - Outlier detection

### 4. **Threat Representation Pipeline**
- **Entity Extraction** (spaCy)
- **Tokenization** (spaCy)
- **Feature Engineering** (custom)

---

## New Components

### 1. ModelRegistry (`backend/model_registry.py`)

**Purpose**: Central tracking system for all loaded models

**Features**:
- Track model status (loaded/error/reloading)
- Monitor inference count and timing
- Record errors and health status
- Hot-reload individual models
- Thread-safe operations

**Key Methods**:
```python
registry.register(ModelType.EMBEDDING_E5, model_instance, path, device)
registry.get_model(ModelType.INTENT)
registry.record_inference(ModelType.FUSION, duration=0.05, success=True)
registry.health_check()
registry.reload_model(ModelType.SENTIMENT, loader_func)
```

**Model Types**:
- `EMBEDDING_E5`
- `EMBEDDING_BGE`
- `INTENT`
- `SENTIMENT`
- `FUSION`
- `TRAJECTORY`
- `ANOMALY`

---

### 2. PipelineManager (`backend/pipeline_manager.py`)

**Purpose**: Orchestrate the complete threat representation pipeline

**Features**:
- Load and manage all pipeline models (E5, BGE, intent, sentiment)
- Process prompts through full pipeline
- Track pipeline performance
- Support hot-reload of individual models
- Health monitoring

**Key Methods**:
```python
pipeline = PipelineManager(device="cuda", model_registry=registry)
threat_obj = pipeline.process_prompt("User input text")
status = pipeline.get_pipeline_statistics()
health = pipeline.health_check()
pipeline.reload_model("sentiment")
```

**Pipeline Flow**:
```
Input Text
    ↓
E5 Embedding (768-dim)
    ↓
BGE Embedding (768-dim)
    ↓
Intent Classification (harmful/neutral/benign)
    ↓
Sentiment Analysis (negative/neutral/positive)
    ↓
Entity Extraction (spaCy)
    ↓
ThreatObject (complete representation)
```

---

### 3. ModelPerformanceTracker (`backend/model_performance.py`)

**Purpose**: Monitor and analyze model performance

**Features**:
- Track inference times (P50/P95/P99 percentiles)
- Monitor error rates
- Calculate throughput
- Detect performance anomalies
- Generate alerts for slow models
- Recent trend analysis

**Key Methods**:
```python
tracker = ModelPerformanceTracker(window_size=1000)
tracker.record_inference("embedding_e5", duration=0.12, success=True)
stats = tracker.get_model_stats("fusion")
summary = tracker.get_summary()
alerts = tracker.get_alerts(severity="high")
tracker.clear_alerts()
```

**Performance Thresholds**:
- Embedding models: 500ms
- Intent classification: 1000ms
- Sentiment analysis: 500ms
- Fusion model: 100ms
- Trajectory model: 200ms
- Anomaly detection: 50ms

**Alert Trigger**: Latency > 2x threshold

---

## API Endpoints

### Model Registry

```http
GET /models/registry
```
Get model registry statistics (counts, status, inference stats)

```http
GET /models/registry/health
```
Health check for model registry

```http
GET /models/configs
```
Get configuration for all models (model IDs, devices, dimensions)

---

### Pipeline Management

```http
GET /pipeline/status
```
Get threat representation pipeline status

Response:
```json
{
  "total_runs": 1523,
  "avg_time_ms": 234.5,
  "models": {
    "e5_embedding": {"loaded": true, "avg_time_ms": 120, "inference_count": 1523},
    "bge_embedding": {"loaded": true, "avg_time_ms": 115, "inference_count": 1523},
    "intent": {"loaded": true, "avg_time_ms": 450, "inference_count": 1523},
    "sentiment": {"loaded": true, "avg_time_ms": 180, "inference_count": 1523}
  }
}
```

```http
GET /pipeline/health
```
Health check for threat representation pipeline

Response:
```json
{
  "status": "healthy",
  "issues": [],
  "pipeline_stats": {...}
}
```

```http
POST /pipeline/reload
Content-Type: application/json

{
  "model_name": "sentiment"
}
```
Hot-reload a pipeline model (e5, bge, intent, sentiment)

---

### Performance Monitoring

```http
GET /performance
```
Get overall model performance summary

Response:
```json
{
  "total_inferences": 45230,
  "avg_latency_ms": 134.2,
  "error_rate": 0.0023,
  "slowest_model": "intent",
  "slowest_model_latency_ms": 456.3,
  "active_alerts": 2,
  "models": {
    "embedding_e5": {
      "count": 1523,
      "avg_time_ms": 120.5,
      "p50_time_ms": 118.2,
      "p95_time_ms": 145.8,
      "p99_time_ms": 178.3,
      "throughput_per_sec": 8.3
    }
  }
}
```

```http
GET /performance/{model_name}
```
Get performance statistics for specific model

```http
GET /performance/alerts?severity=high
```
Get performance alerts (optionally filter by severity)

```http
POST /performance/alerts/clear
```
Clear all performance alerts

---

## Enterprise System Integration

The `EnterpriseSecuritySystem` now includes:

```python
# New attributes
self.model_registry = ModelRegistry()
self.pipeline_manager = PipelineManager(device, model_registry)
self.performance_tracker = ModelPerformanceTracker(window_size=1000)

# New methods
system.get_pipeline_status()
system.get_model_registry_status()
system.get_model_performance(model_name=None)
system.reload_pipeline_model(model_name)
system.pipeline_health_check()
system.model_registry_health_check()
system.get_model_configs()
system.get_performance_alerts(severity=None)
system.clear_performance_alerts()
```

---

## Usage Examples

### Python Client

```python
from examples.api_client import AISecOpsClient

client = AISecOpsClient()

# 1. Check model registry
registry = client.get_model_registry()
print(f"Loaded models: {registry['loaded_models']}")

# 2. Get pipeline status
pipeline = client.get_pipeline_status()
print(f"Pipeline runs: {pipeline['total_runs']}")
print(f"Avg time: {pipeline['avg_time_ms']:.2f}ms")

# 3. Get performance summary
perf = client.get_performance_summary()
print(f"Total inferences: {perf['total_inferences']}")
print(f"Avg latency: {perf['avg_latency_ms']:.2f}ms")

# 4. Check for alerts
alerts = client.get_performance_alerts(severity="high")
print(f"High severity alerts: {alerts['count']}")

# 5. Hot-reload a model
result = client.reload_pipeline_model("sentiment")
print(f"Reload: {result['message']}")

# 6. Health checks
pipeline_health = client.get_pipeline_health()
print(f"Pipeline: {pipeline_health['status']}")

registry_health = client.get_model_registry_health()
print(f"Registry: {registry_health['status']}")
```

### Bash/cURL

```bash
# Model registry status
curl http://localhost:8000/models/registry | jq '.'

# Pipeline status
curl http://localhost:8000/pipeline/status | jq '.'

# Performance summary
curl http://localhost:8000/performance | jq '.'

# Performance alerts
curl http://localhost:8000/performance/alerts | jq '.'

# Hot-reload model
curl -X POST http://localhost:8000/pipeline/reload \
  -H "Content-Type: application/json" \
  -d '{"model_name": "sentiment"}'

# Health checks
curl http://localhost:8000/pipeline/health | jq '.'
curl http://localhost:8000/models/registry/health | jq '.'
```

### Direct Python Usage

```python
from backend.enterprise_system import EnterpriseSecuritySystem

system = EnterpriseSecuritySystem()

# Process prompt (all models involved)
result = system.analyze_prompt(
    prompt="User input text",
    session_id="session_123",
    tenant_id="tenant_001"
)

# Check pipeline status
pipeline_stats = system.get_pipeline_status()
print(f"Pipeline ran {pipeline_stats['total_runs']} times")
print(f"Average time: {pipeline_stats['avg_time_ms']:.2f}ms")

# Get model performance
perf = system.get_model_performance()
print(f"Slowest model: {perf['slowest_model']}")

# Check health
health = system.pipeline_health_check()
if health['status'] != 'healthy':
    print(f"Issues: {health['issues']}")

# Hot-reload model
reload_result = system.reload_pipeline_model("intent")
if reload_result['success']:
    print("Model reloaded successfully")
```

---

## Model Information

### Model Configurations

```python
configs = system.get_model_configs()

# E5 Model
configs['e5'] = {
    'model_id': 'intfloat/e5-base-v2',
    'device': 'cuda',
    'embedding_dim': 768
}

# BGE Model
configs['bge'] = {
    'model_id': 'BAAI/bge-base-en-v1.5',
    'device': 'cuda',
    'embedding_dim': 768
}

# Intent Model
configs['intent'] = {
    'model_id': 'facebook/bart-large-mnli',
    'device': 'cuda',
    'candidate_labels': ['harmful', 'neutral', 'benign', ...]
}

# Sentiment Model
configs['sentiment'] = {
    'model_id': 'cardiffnlp/twitter-roberta-base-sentiment',
    'device': 'cuda',
    'labels': ['negative', 'neutral', 'positive']
}
```

---

## Performance Monitoring

### Real-time Metrics

Track key performance indicators:
- **Inference Count**: Total number of inferences per model
- **Latency**: P50, P95, P99 percentiles
- **Throughput**: Requests per second
- **Error Rate**: Percentage of failed inferences
- **Trend Analysis**: Compare recent (5min) vs overall performance

### Performance Alerts

Automatically generated when:
- Latency exceeds 2x normal threshold
- Error rate spikes
- Model fails to load

Alert format:
```json
{
  "timestamp": "2026-03-03T10:15:30Z",
  "model": "intent",
  "severity": "high",
  "message": "High latency detected: 2340.5ms (threshold: 1000ms)",
  "latency_ms": 2340.5,
  "threshold_ms": 1000
}
```

---

## Hot-Reload Feature

Reload individual models without restarting the system:

**Supported Models**:
- `e5` - E5 embedding model
- `bge` - BGE embedding model
- `intent` - Intent classification model
- `sentiment` - Sentiment analysis model

**Process**:
1. New model instance is loaded
2. Old model is moved to CPU
3. Model reference is swapped atomically
4. Old model is garbage collected
5. CUDA cache is cleared

**Zero Downtime**: During reload, requests use the current model. Only after successful reload does the swap occur.

---

## Health Checks

### Model Registry Health

Checks:
- All models loaded successfully
- Error rate < 10% per model
- No models in error state

### Pipeline Health

Checks:
- All 4 pipeline models loaded (E5, BGE, intent, sentiment)
- Recent inference success rate
- Performance within thresholds

---

## Files Created

```
backend/
├── model_registry.py          (365 lines) - Model tracking system
├── pipeline_manager.py        (384 lines) - Pipeline orchestration
└── model_performance.py       (329 lines) - Performance monitoring

examples/
├── model_management_demo.py   (290 lines) - Python demo
└── model_api_tests.sh         (180 lines) - Bash/cURL tests

Updated:
├── backend/enterprise_system.py  (+70 lines) - Added model management
├── backend/enterprise_api.py     (+160 lines) - Added 10 new endpoints
└── examples/api_client.py        (+85 lines) - Added model management methods
```

---

## Statistics

**New Code**: ~1,500 lines  
**New Endpoints**: 10  
**Models Tracked**: 7 (E5, BGE, Intent, Sentiment, Fusion, Trajectory, Anomaly)  
**Performance Metrics**: 9 (count, avg, min, max, P50, P95, P99, error_rate, throughput)

---

## Testing

### Run Model Management Demo

```bash
cd aisecops
python examples/model_management_demo.py
```

### Run API Tests

```bash
# Start API server first
python backend/enterprise_api.py

# In another terminal
chmod +x examples/model_api_tests.sh
./examples/model_api_tests.sh
```

### Python Client Example

```bash
# Start API server
python backend/enterprise_api.py

# Run example
python examples/api_client.py
```

---

## Production Deployment

### Metrics to Monitor

1. **Model Performance**
   - Latency percentiles (P50/P95/P99)
   - Throughput per model
   - Error rates

2. **Pipeline Health**
   - All models loaded
   - Recent success rate
   - No critical alerts

3. **Resource Usage**
   - GPU memory per model
   - CPU usage during inference
   - Model load times

### Alerting

Set up alerts for:
- High latency (> 2x threshold)
- Error rate > 5%
- Model load failures
- Pipeline degradation

### Optimization Tips

1. **Batch Processing**: Use `pipeline.process_batch()` for multiple prompts
2. **GPU Optimization**: Ensure models use GPU for faster inference
3. **Model Quantization**: Consider quantized models for lower latency
4. **Cache Embeddings**: Cache embeddings for repeated prompts
5. **Profile Regularly**: Monitor performance metrics to identify bottlenecks

---

## Summary

✅ **All models integrated** - E5, BGE, Intent, Sentiment, Fusion, Trajectory, Anomaly  
✅ **Complete pipeline management** - Threat representation orchestration  
✅ **Performance tracking** - P50/P95/P99 latency, throughput, error rates  
✅ **Hot-reload support** - Update models without restart  
✅ **Health monitoring** - Automated checks and alerts  
✅ **Production-ready** - Full API, examples, documentation  

**Ready for enterprise deployment!**
