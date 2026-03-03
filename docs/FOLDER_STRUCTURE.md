# AISecOps Enterprise Backend - Folder Structure

```
aisecops/
├── backend/
│   ├── __init__.py
│   ├── config.py                    # System configuration
│   ├── main.py                      # Original API (Phase 1-3)
│   ├── integrated_system.py         # Core integrated system
│   ├── integrated_demo.py           # Demo script
│   │
│   ├── enterprise_system.py         # ✨ Enterprise system wrapper
│   ├── enterprise_api.py            # ✨ FastAPI with all enterprise endpoints
│   ├── database.py                  # ✨ SQLite persistence layer
│   ├── model_versioning.py          # ✨ Model version management
│   ├── scheduler.py                 # ✨ Background task scheduler
│   │
│   ├── tenants/                     # ✨ Multi-tenant support
│   │   ├── __init__.py
│   │   ├── tenant_manager.py        # Tenant CRUD operations
│   │   └── tenant_policy.py         # Tenant-specific policies
│   │
│   ├── observability/               # ✨ Metrics & monitoring
│   │   ├── __init__.py
│   │   ├── metrics.py               # Metrics engine (trends, heatmaps)
│   │   └── drift.py                 # Drift detection (KL, Wasserstein)
│   │
│   ├── adaptive/                    # ✨ Adaptive learning
│   │   ├── __init__.py
│   │   ├── feedback_store.py        # Feedback collection
│   │   ├── dataset_builder.py       # Training dataset builder
│   │   └── retrain.py               # Model retraining pipeline
│   │
│   ├── redteam/                     # ✨ Red team simulation
│   │   ├── __init__.py
│   │   ├── attack_generator.py      # Generate adversarial attacks
│   │   ├── adversarial_runner.py    # Run attacks against system
│   │   └── report_builder.py        # Build robustness reports
│   │
│   └── intelligence/                # Existing intelligence layer
│       ├── __init__.py
│       ├── intelligence_api.py
│       ├── policy_engine.py
│       ├── risk_engine.py
│       ├── escalation_engine.py
│       ├── session_manager.py
│       └── soc_logger.py
│
├── data/
│   ├── aisecops.db                  # ✨ SQLite database
│   ├── baseline_scores.json         # ✨ Drift detection baseline
│   ├── security_events.jsonl        # Global security log
│   ├── fusion_dataset.json          # Original training data
│   ├── fusion_dataset_retrain.json  # ✨ Merged training data
│   ├── tenants/                     # ✨ Per-tenant logs
│   │   └── {tenant_id}/
│   │       └── security_events.jsonl
│   └── redteam_reports/             # ✨ Red team test reports
│       └── redteam_report_*.json
│
├── models/
│   ├── fusion_model.pt              # Active fusion model
│   ├── fusion_threshold.json        # Active threshold
│   ├── fusion_model_v*.pt           # ✨ Versioned models
│   ├── fusion_threshold_v*.json     # ✨ Versioned thresholds
│   └── metadata.json                # ✨ Model version metadata
│
├── examples/                        # ✨ API usage examples
│   ├── api_tests.sh                 # cURL test suite (bash)
│   ├── api_client.py                # Python client library
│   ├── quickstart.ps1               # PowerShell quickstart
│   └── quickstart_demo.py           # Python demo script
│
├── ENTERPRISE_BACKEND.md            # ✨ Complete documentation
├── .env.example                     # ✨ Configuration template
└── requirements.txt                 # Updated dependencies
```

## Module Summary

### Core System
- `integrated_system.py`: Phase 1-3 system (unchanged)
- `enterprise_system.py`: Enterprise wrapper with all new features

### Multi-Tenant (`backend/tenants/`)
- `tenant_manager.py`: CRUD for tenants, custom thresholds, tier mappings
- `tenant_policy.py`: Apply tenant-specific policies during inference

### Observability (`backend/observability/`)
- `metrics.py`: Parse logs, compute threat rates, distributions, trends, heatmaps
- `drift.py`: KL divergence, Wasserstein distance, baseline management

### Adaptive Learning (`backend/adaptive/`)
- `feedback_store.py`: Collect user feedback (predicted vs true labels)
- `dataset_builder.py`: Merge original + feedback data
- `retrain.py`: Full retraining pipeline with threshold optimization

### Red Team (`backend/redteam/`)
- `attack_generator.py`: Generate prompt injections, escalations, feature attacks
- `adversarial_runner.py`: Execute attacks, measure robustness
- `report_builder.py`: Build comprehensive test reports with recommendations

### Infrastructure
- `database.py`: SQLite layer (tenants, feedback, drift, model versions)
- `model_versioning.py`: Track versions, hot swap without restart
- `scheduler.py`: APScheduler for drift scans, retraining, archival
- `enterprise_api.py`: FastAPI with 30+ endpoints

## New Dependencies
- `APScheduler>=3.10.4`: Background task scheduling

## Key Features

✅ Multi-tenant isolation with custom policies  
✅ Real-time metrics and observability  
✅ Distribution drift detection  
✅ Feedback-driven adaptive learning  
✅ Hot model swapping (no restart)  
✅ Adversarial robustness testing  
✅ Automated maintenance tasks  
✅ SQLite persistence for all state  
✅ Production-ready FastAPI  
✅ Comprehensive API examples  

## No Changes to Existing Code
- Fusion model architecture: unchanged
- Feature definitions: unchanged  
- Intelligence layer: unchanged  
- Phase 1-3 functionality: fully preserved  

All extensions are additive and production-grade.
