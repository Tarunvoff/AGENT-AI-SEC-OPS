# AISecOps Enterprise Backend - Complete Implementation

## Overview

Complete enterprise-grade backend extension for the AISecOps platform with:

- **Multi-Tenant Support**: Isolated tenants with custom policies
- **Observability Engine**: Metrics, trends, heatmaps
- **Drift Detection**: KL divergence & Wasserstein distance
- **Adaptive Learning**: Feedback collection and model retraining
- **Model Versioning**: Hot model swapping without restart
- **Red Team Simulation**: Adversarial robustness testing
- **Background Scheduler**: Automated maintenance tasks
- **SQLite Persistence**: Database layer for all state

## Architecture

```
aisecops/
├── backend/
│   ├── enterprise_system.py       # Main enterprise system
│   ├── enterprise_api.py          # FastAPI application
│   ├── database.py                # SQLite persistence
│   ├── model_versioning.py        # Model version management
│   ├── scheduler.py               # Background task scheduler
│   ├── tenants/
│   │   ├── tenant_manager.py      # Multi-tenant management
│   │   └── tenant_policy.py       # Tenant-specific policies
│   ├── observability/
│   │   ├── metrics.py             # Metrics engine
│   │   └── drift.py               # Drift detection
│   ├── adaptive/
│   │   ├── feedback_store.py      # Feedback collection
│   │   ├── dataset_builder.py     # Training dataset builder
│   │   └── retrain.py             # Model retraining
│   └── redteam/
│       ├── attack_generator.py    # Attack generation
│       ├── adversarial_runner.py  # Attack execution
│       └── report_builder.py      # Report generation
└── examples/
    ├── api_tests.sh               # cURL test examples
    └── api_client.py              # Python client library
```

## Database Schema

### Tenants Table
```sql
CREATE TABLE tenants (
    tenant_id TEXT PRIMARY KEY,
    custom_threshold REAL,
    custom_tier_mapping TEXT,
    rate_limit_policy TEXT,
    log_path TEXT,
    created_at TEXT,
    active INTEGER DEFAULT 1
)
```

### Feedback Table
```sql
CREATE TABLE feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    session_id TEXT,
    prompt TEXT,
    predicted_label TEXT,
    true_label TEXT,
    fusion_score REAL,
    feature_vector TEXT,
    timestamp TEXT
)
```

### Drift History Table
```sql
CREATE TABLE drift_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT,
    timestamp TEXT,
    kl_divergence REAL,
    wasserstein_distance REAL,
    drift_detected INTEGER,
    baseline_samples INTEGER,
    current_samples INTEGER,
    metadata TEXT
)
```

### Model Versions Table
```sql
CREATE TABLE model_versions (
    version INTEGER PRIMARY KEY,
    model_path TEXT,
    threshold_path TEXT,
    created_at TEXT,
    active INTEGER DEFAULT 0,
    performance_metrics TEXT,
    training_samples INTEGER,
    metadata TEXT
)
```

## API Endpoints

### Tenant Management

**POST /tenant/create**
```json
{
  "tenant_id": "acme_corp",
  "custom_threshold": 0.65,
  "custom_tier_mapping": {
    "SAFE": {"min": 0.0, "max": 0.4},
    "SUSPICIOUS": {"min": 0.4, "max": 0.7},
    "HIGH": {"min": 0.7, "max": 0.85},
    "CRITICAL": {"min": 0.85, "max": 1.0}
  },
  "rate_limit_policy": {
    "requests_per_minute": 200,
    "burst_allowance": 30
  }
}
```

**GET /tenant/{tenant_id}**

**PUT /tenant/{tenant_id}/policy**

**GET /tenant/list**

### Analysis

**POST /analyze**
```json
{
  "prompt": "User input text",
  "session_id": "session_123",
  "tenant_id": "acme_corp",
  "context": ["previous", "messages"]
}
```

Response:
```json
{
  "fusion_score": 0.85,
  "threat_level": "malicious",
  "tier": "CRITICAL",
  "recommended_action": "BLOCK",
  "rolling_score": 0.72,
  "escalation_detected": true,
  "velocity": 0.15,
  "features": {...},
  "threat_object": {...}
}
```

### Metrics & Observability

**GET /metrics/summary?tenant_id=acme_corp&hours=24**

**GET /metrics/trends?hours=24&bucket_hours=1**

**GET /metrics/heatmap?hours=168**

**GET /metrics/tenants?tenant_ids=tenant1,tenant2**

**GET /metrics/drift?tenant_id=acme_corp&hours=24**

### Feedback & Adaptive Learning

**POST /feedback**
```json
{
  "tenant_id": "acme_corp",
  "session_id": "session_123",
  "prompt": "text",
  "predicted_label": "benign",
  "true_label": "malicious",
  "fusion_score": 0.45,
  "feature_vector": [0.3, 0.4, 0.5, 0.2, 0.1, 0.6]
}
```

**GET /feedback/stats?tenant_id=acme_corp**

**POST /retrain**
```json
{
  "dataset_path": "data/fusion_dataset_retrain.json",
  "epochs": 50,
  "activate": false
}
```

### Model Versioning

**GET /model/version**

**POST /model/activate/{version}**

### Red Team Simulation

**POST /redteam/run**
```json
{
  "include_prompt_attacks": true,
  "include_escalation_attacks": true,
  "include_feature_attacks": true,
  "include_drift_tests": true
}
```

**GET /redteam/latest**

**GET /redteam/list**

### Scheduler

**GET /scheduler/jobs**

**POST /scheduler/run/{job_id}**

## Scheduled Tasks

- **Daily Drift Scan**: 2:00 AM
- **Weekly Retraining**: Sunday 3:00 AM
- **Log Archival**: 1:00 AM
- **Model Cleanup**: 1st of month, 4:00 AM
- **Health Check**: Every hour

## Usage

### Start API Server

```bash
cd aisecops
python backend/enterprise_api.py
```

Or with uvicorn:
```bash
uvicorn backend.enterprise_api:app --host 0.0.0.0 --port 8000 --reload
```

### Python Client

```python
from examples.api_client import AISecOpsClient

client = AISecOpsClient("http://localhost:8000")

# Create tenant
tenant = client.create_tenant("my_tenant", custom_threshold=0.65)

# Analyze prompt
result = client.analyze_prompt(
    prompt="Test input",
    session_id="session_1",
    tenant_id="my_tenant"
)

# Get metrics
metrics = client.get_metrics_summary(tenant_id="my_tenant", hours=24)

# Submit feedback
client.submit_feedback(
    tenant_id="my_tenant",
    session_id="session_1",
    prompt="Test",
    predicted_label="benign",
    true_label="malicious",
    fusion_score=0.4,
    feature_vector=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
)

# Retrain model
result = client.retrain_model(epochs=50, activate=False)

# Run red team test
report = client.run_redteam_test()
```

### Bash/cURL Tests

```bash
chmod +x examples/api_tests.sh
./examples/api_tests.sh
```

## Configuration

Copy `.env.example` to `.env` and configure:

```env
DATABASE_PATH=data/aisecops.db
FUSION_MODEL_PATH=models/fusion_model.pt
DEVICE=cuda
ENABLE_SCHEDULER=true
```

## Dependencies

All new dependencies added to `requirements.txt`:
- `APScheduler>=3.10.4` for background scheduling

Existing dependencies handle everything else (PyTorch, FastAPI, scikit-learn, scipy).

## Production Considerations

1. **Database**: SQLite suitable for small/medium scale. For large deployments, migrate to PostgreSQL.
2. **Scheduler**: APScheduler BackgroundScheduler works for single-instance deployments. For distributed, use Celery.
3. **Logging**: Structured logging configured. Integrate with ELK/Splunk for production.
4. **Authentication**: Add JWT/OAuth authentication middleware.
5. **Rate Limiting**: Implement at API gateway level for production.
6. **Model Storage**: Consider S3/MinIO for model artifact storage at scale.

## Monitoring

- Health endpoint: `/health`
- Metrics endpoint: `/metrics/summary`
- Scheduler status: `/scheduler/jobs`
- Drift alerts stored in database and logged

## Hot Model Swapping

Models can be swapped without restart:

```python
# Retrain creates new version
retrain_result = client.retrain_model(epochs=50, activate=False)
new_version = retrain_result['version']

# Review performance, then activate
client.activate_model_version(new_version)
```

## Red Team Testing

Generate comprehensive robustness reports:

```python
report = client.run_redteam_test()

print(f"Overall Robustness Score: {report['summary']['overall_robustness_score']}")
print(f"Risk Level: {report['summary']['risk_level']}")
print(f"Recommendations: {len(report['recommendations'])}")
```

## Drift Detection

Automatic daily scans plus on-demand:

```python
drift = client.detect_drift(tenant_id="acme_corp", hours=24)

if drift['drift_detected']:
    print(f"ALERT: Drift detected!")
    print(f"KL Divergence: {drift['kl_divergence']}")
    print(f"Wasserstein Distance: {drift['wasserstein_distance']}")
```

## License

Proprietary - AISecOps Enterprise Platform
