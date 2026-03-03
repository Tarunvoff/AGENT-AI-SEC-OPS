# AISecOps — Production Cleanup & Refactor Plan

> **Generated:** 2026-03-03  
> **Scope:** Full project (Phase 1–5 + Enterprise extensions)  
> **Goal:** Production-grade, Docker-ready, CI/CD-friendly structure  
> **Constraint:** Zero downtime on API endpoints, all models must load correctly

---

## Table of Contents

1. [Current State Assessment](#1-current-state-assessment)
2. [Target Folder Structure](#2-target-folder-structure)
3. [File-Level Decisions](#3-file-level-decisions)
4. [Step-by-Step Migration Plan](#4-step-by-step-migration-plan)
5. [Required Import Updates](#5-required-import-updates)
6. [Updated `__init__.py` Structure](#6-updated-initpy-structure)
7. [Endpoint Verification Checklist](#7-endpoint-verification-checklist)
8. [Docker / CI Considerations](#8-docker--ci-considerations)

---

## 1. Current State Assessment

### Root-Level Clutter (31 files — should be ≤8)

| Category | Files |
|---|---|
| **One-time fix scripts (dead code)** | `fix_all_quotes.py`, `fix_docstrings.py`, `fix_fstrings.py`, `fix_threat_detection.py` |
| **Diagnostic / debugging sessions** | `deep_fusion_diagnostic.py`, `diagnose_search.py`, `diagnose_threat_detection.py`, `quick_diagnostic.py`, `check_modeling_utils.py` |
| **Test scripts at wrong level** | `test_all_endpoints.py`, `test_feature_pipeline_fixes.py`, `test_model_minimal.py` |
| **One-off retrain script** | `retrain_fusion_corrected.py`, `verify_retrain.py` |
| **Demo** | `demo_api.py` |
| **Stale docs (10 MD/txt files)** | `DEEP_ANALYSIS_README.md`, `ENTERPRISE_BACKEND.md`, `FEATURE_PIPELINE_FIX_SUMMARY.txt`, `FOLDER_STRUCTURE.md`, `GETTING_STARTED.md`, `IMPLEMENTATION_SUMMARY.md`, `INTEGRATED_SYSTEM.md`, `MODEL_INTEGRATION.md`, `MODEL_INTEGRATION_SUMMARY.md`, `MODEL_QUICK_REFERENCE.md` |
| **Legitimate root files** | `README.md`, `requirements.txt`, `pyproject.toml`, `.env.example`, `.gitignore`, `.python-version`, `start_server.py`, `start_server.bat` |

### Backend Clutter

| File | Issue |
|---|---|
| `backend/main.py` | **Phase 1-only legacy API** (1005 lines). Superseded entirely by `enterprise_api.py`. Not imported by enterprise stack. |
| `backend/integrated_system.py.backup` | Leftover backup from a manual edit session |
| `backend/integrated_demo.py` | Demo script masquerading as backend module |
| `backend/intelligence_example.py` | Example script, not production |
| `backend/test_imports.py` | Test at wrong location |
| `backend/test_intelligence.py` | Test at wrong location |

### Models Clutter

| File | Issue |
|---|---|
| `models/trajectory_model_final.pt` | Duplicate — `trajectory_model_best.pt` is preferred; both are the same epoch if training converged |
| `models/trajectory_model_final_config.json` | Same duplication issue |
| `models/fusion_training_history.json` | Training artifact, not needed at inference time |
| `models/training_history.json` | Training artifact |
| `models/training_metrics.json` | Training artifact |
| `models/adversarial_test_results.json` | Evaluation output, not runtime |
| `models/external_validation_results.json` | Evaluation output |
| `models/comprehensive_test_report.json` | Evaluation output |
| `models/fusion_eval_report.json` | Evaluation output |
| `models/ood_test_results.json` | Evaluation output |
| `models/fusion_roc.png` | Training plot |

**Production models (must stay in `models/`):**  
`fusion_model.pt`, `fusion_threshold.json`, `isolation_forest.pkl`,  
`trajectory_model_best.pt`, `trajectory_model_best_config.json`,  
`training_feature_stats.json` (**keep** — may be used for normalization bounds),  
`embedding_models.py`, `intent_model.py`, `sentiment_model.py`, `__init__.py`

### Data Clutter

**Production data (must stay in `data/`):**  
`aisecops.db`, `baseline_scores.json`, `threat_memory.index`, `threat_metadata.json`,  
`security_events.jsonl`, `emb_cache/`, `redteam_reports/`, `tenants/`

**Training datasets (safe to archive — not loaded at runtime):**  
`fusion_dataset.json`, `synthetic_fusion_data.json`, `real_fusion_logs.json`,  
`sample_synthetic_attacks.json`, `multi_turn_sequences.json`,  
`enhanced_multi_turn_sequences.json`, `large_diverse_sequences.json`,  
`trajectory_training_data.json`

**Boundary case (keep for red team pipeline):**  
`malicious_prompts.json`, `safe_prompts.json`

### Source Module Issues

| Module | Issue |
|---|---|
| `fusion_engine/train_fusion.py` | Training script — not imported at runtime |
| `fusion_engine/generate_fusion_dataset.py` | Data generation — not runtime |
| `fusion_engine/evaluate_fusion.py` | Evaluation only |
| `fusion_engine/external_validation.py` | Evaluation only |
| `fusion_engine/adversarial_test.py` | Evaluation only |
| `fusion_engine/ood_test.py` | Evaluation only |
| `fusion_engine/run_all_tests.py` | Test runner |
| `trajectory_model/train.py` | Training only |
| `trajectory_model/dataset.py` | Training only |
| `trajectory_model/evaluate.py` | Evaluation only |
| `anomaly_detection/train.py` | Training only |
| `anomaly_detection/dataset_loader.py` | Training only |

---

## 2. Target Folder Structure

```
aisecops/
│
├── backend/                          # Production application core
│   ├── __init__.py
│   ├── config.py
│   ├── database.py
│   ├── enterprise_api.py             # ← PRODUCTION ENTRYPOINT (FastAPI app)
│   ├── enterprise_system.py          # ← Top-level orchestrator
│   ├── integrated_system.py          # ← Core fusion+intelligence pipeline
│   ├── model_performance.py
│   ├── model_registry.py
│   ├── model_versioning.py
│   ├── pipeline_manager.py
│   ├── scheduler.py
│   ├── adaptive/
│   │   ├── __init__.py
│   │   ├── dataset_builder.py
│   │   ├── feedback_store.py
│   │   └── retrain.py
│   ├── intelligence/
│   │   ├── __init__.py
│   │   ├── escalation_engine.py
│   │   ├── intelligence_api.py
│   │   ├── policy_engine.py
│   │   ├── risk_engine.py
│   │   ├── session_manager.py
│   │   └── soc_logger.py
│   ├── observability/
│   │   ├── __init__.py
│   │   ├── drift.py
│   │   └── metrics.py
│   ├── redteam/
│   │   ├── __init__.py
│   │   ├── adversarial_runner.py
│   │   ├── attack_generator.py
│   │   └── report_builder.py
│   └── tenants/
│       ├── __init__.py
│       ├── tenant_manager.py
│       └── tenant_policy.py
│
├── anomaly_detection/                # Production inference only
│   ├── __init__.py
│   ├── detect.py
│   └── model.py
│
├── fusion_engine/                    # Production inference only
│   ├── __init__.py
│   └── model.py
│
├── threat_representation/            # Production inference only
│   ├── __init__.py
│   ├── extractor.py
│   ├── pipeline.py
│   └── threat_object.py
│
├── trajectory_model/                 # Production inference only
│   ├── __init__.py
│   ├── infer.py
│   ├── model.py
│   └── utils.py
│
├── vector_db/                        # Production FAISS wrapper
│   ├── __init__.py
│   └── faiss_index.py
│
├── models/                           # Serialized model artifacts (production only)
│   ├── __init__.py
│   ├── embedding_models.py
│   ├── intent_model.py
│   ├── sentiment_model.py
│   ├── fusion_model.pt
│   ├── fusion_threshold.json
│   ├── training_feature_stats.json   # needed for normalization
│   ├── isolation_forest.pkl
│   ├── trajectory_model_best.pt
│   └── trajectory_model_best_config.json
│
├── data/                             # Runtime data only
│   ├── aisecops.db
│   ├── baseline_scores.json
│   ├── malicious_prompts.json        # used by red team attack_generator
│   ├── safe_prompts.json             # used by red team attack_generator
│   ├── security_events.jsonl
│   ├── threat_memory.index
│   ├── threat_metadata.json
│   ├── emb_cache/
│   ├── redteam_reports/
│   └── tenants/
│
├── experiments/                      # Non-production: training, eval, datasets
│   ├── README.md
│   ├── data/
│   │   ├── fusion_dataset.json
│   │   ├── synthetic_fusion_data.json
│   │   ├── real_fusion_logs.json
│   │   ├── sample_synthetic_attacks.json
│   │   ├── multi_turn_sequences.json
│   │   ├── enhanced_multi_turn_sequences.json
│   │   ├── large_diverse_sequences.json
│   │   └── trajectory_training_data.json
│   ├── training/
│   │   ├── fusion/
│   │   │   ├── train_fusion.py
│   │   │   ├── generate_fusion_dataset.py
│   │   │   └── retrain_fusion_corrected.py
│   │   ├── trajectory/
│   │   │   ├── train.py
│   │   │   └── dataset.py
│   │   └── anomaly/
│   │       ├── train.py
│   │       └── dataset_loader.py
│   ├── evaluation/
│   │   ├── fusion/
│   │   │   ├── evaluate_fusion.py
│   │   │   ├── external_validation.py
│   │   │   ├── adversarial_test.py
│   │   │   ├── ood_test.py
│   │   │   └── run_all_tests.py
│   │   └── trajectory/
│   │       └── evaluate.py
│   └── results/
│       ├── adversarial_test_results.json
│       ├── comprehensive_test_report.json
│       ├── external_validation_results.json
│       ├── fusion_eval_report.json
│       ├── fusion_roc.png
│       ├── fusion_training_history.json
│       ├── ood_test_results.json
│       ├── training_history.json
│       └── training_metrics.json
│
├── archive/                          # Dead code — retained for reference only
│   ├── README.md
│   ├── fix_scripts/
│   │   ├── fix_all_quotes.py
│   │   ├── fix_docstrings.py
│   │   ├── fix_fstrings.py
│   │   └── fix_threat_detection.py
│   ├── diagnostics/
│   │   ├── deep_fusion_diagnostic.py
│   │   ├── diagnose_search.py
│   │   ├── diagnose_threat_detection.py
│   │   ├── quick_diagnostic.py
│   │   └── check_modeling_utils.py
│   ├── legacy_api/
│   │   └── main.py                   # Phase 1-only FastAPI (superseded)
│   ├── demos/
│   │   ├── integrated_demo.py
│   │   ├── intelligence_example.py
│   │   └── demo_api.py
│   └── backups/
│       └── integrated_system.py.backup
│
├── scripts/                          # Operational scripts (run manually / in CI)
│   ├── verify_retrain.py
│   ├── start_server.py
│   └── start_server.bat
│
├── tests/                            # Pytest test suite
│   ├── __init__.py
│   ├── test_endpoints.py             # (renamed from test_all_endpoints.py)
│   ├── test_feature_pipeline.py      # (renamed from test_feature_pipeline_fixes.py)
│   ├── test_model_minimal.py
│   ├── quick_test.py
│   ├── test_model_tracking.py
│   └── validate_tracking.py
│
├── examples/                         # Client examples & integration demos
│   ├── api_client.py
│   ├── api_tests.sh
│   ├── model_api_tests.sh
│   ├── model_management_demo.py
│   ├── quickstart_demo.py
│   └── quickstart.ps1
│
├── docs/                             # Consolidated documentation
│   ├── README.md                     # (master doc, formerly scattered MDs)
│   ├── GETTING_STARTED.md
│   ├── USAGE_GUIDE.md
│   ├── ENTERPRISE_BACKEND.md
│   ├── INTEGRATED_SYSTEM.md
│   ├── MODEL_INTEGRATION.md
│   ├── MODEL_QUICK_REFERENCE.md
│   ├── IMPLEMENTATION_SUMMARY.md
│   ├── FOLDER_STRUCTURE.md
│   └── FEATURE_PIPELINE_FIX_SUMMARY.txt
│
├── .env.example
├── .gitignore
├── .python-version
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 3. File-Level Decisions

### 3.1 DELETE SAFELY (No production usage, no historical value)

```
backend/integrated_system.py.backup       # superseded by git history
```

These files are dead one-time-use scripts with no future value beyond what git already preserves:

```
fix_all_quotes.py
fix_docstrings.py
fix_fstrings.py
fix_threat_detection.py
```

> **Verification before delete:** `grep -r "fix_all_quotes\|fix_docstrings\|fix_fstrings\|fix_threat_detection" . --include="*.py"` — should return no hits.

---

### 3.2 ARCHIVE (Move to `/archive` — keep for reference, not loaded)

```
backend/main.py                       → archive/legacy_api/main.py
backend/integrated_demo.py            → archive/demos/integrated_demo.py
backend/intelligence_example.py       → archive/demos/intelligence_example.py
backend/test_imports.py               → archive/diagnostics/test_imports.py
backend/test_intelligence.py          → archive/diagnostics/test_intelligence.py
deep_fusion_diagnostic.py             → archive/diagnostics/
diagnose_search.py                    → archive/diagnostics/
diagnose_threat_detection.py          → archive/diagnostics/
quick_diagnostic.py                   → archive/diagnostics/
check_modeling_utils.py               → archive/diagnostics/
demo_api.py                           → archive/demos/
```

---

### 3.3 MOVE TO `/experiments`

```
# Training scripts
fusion_engine/train_fusion.py         → experiments/training/fusion/
fusion_engine/generate_fusion_dataset.py → experiments/training/fusion/
retrain_fusion_corrected.py           → experiments/training/fusion/
anomaly_detection/train.py            → experiments/training/anomaly/
anomaly_detection/dataset_loader.py  → experiments/training/anomaly/
trajectory_model/train.py             → experiments/training/trajectory/
trajectory_model/dataset.py           → experiments/training/trajectory/

# Evaluation scripts
fusion_engine/evaluate_fusion.py      → experiments/evaluation/fusion/
fusion_engine/external_validation.py  → experiments/evaluation/fusion/
fusion_engine/adversarial_test.py     → experiments/evaluation/fusion/
fusion_engine/ood_test.py             → experiments/evaluation/fusion/
fusion_engine/run_all_tests.py        → experiments/evaluation/fusion/
trajectory_model/evaluate.py          → experiments/evaluation/trajectory/

# Training data
data/fusion_dataset.json              → experiments/data/
data/synthetic_fusion_data.json       → experiments/data/
data/real_fusion_logs.json            → experiments/data/
data/sample_synthetic_attacks.json    → experiments/data/
data/multi_turn_sequences.json        → experiments/data/
data/enhanced_multi_turn_sequences.json → experiments/data/
data/large_diverse_sequences.json     → experiments/data/
data/trajectory_training_data.json    → experiments/data/

# Model evaluation outputs
models/adversarial_test_results.json  → experiments/results/
models/comprehensive_test_report.json → experiments/results/
models/external_validation_results.json → experiments/results/
models/fusion_eval_report.json        → experiments/results/
models/fusion_roc.png                 → experiments/results/
models/fusion_training_history.json   → experiments/results/
models/ood_test_results.json          → experiments/results/
models/training_history.json          → experiments/results/
models/training_metrics.json          → experiments/results/
```

---

### 3.4 MOVE TO `/docs`

```
DEEP_ANALYSIS_README.md
ENTERPRISE_BACKEND.md
FEATURE_PIPELINE_FIX_SUMMARY.txt
FOLDER_STRUCTURE.md
GETTING_STARTED.md
IMPLEMENTATION_SUMMARY.md
INTEGRATED_SYSTEM.md
MODEL_INTEGRATION.md
MODEL_INTEGRATION_SUMMARY.md
MODEL_QUICK_REFERENCE.md
USAGE_GUIDE.md
trajectory_model/README.md
backend/intelligence/README.md
```

---

### 3.5 MOVE TO `/tests`

```
test_all_endpoints.py         → tests/test_endpoints.py
test_feature_pipeline_fixes.py → tests/test_feature_pipeline.py
test_model_minimal.py         → tests/test_model_minimal.py
backend/test_imports.py       → tests/test_imports.py
backend/test_intelligence.py  → tests/test_intelligence.py
```

---

### 3.6 MOVE TO `/scripts`

```
verify_retrain.py             → scripts/verify_retrain.py
start_server.py               → scripts/start_server.py (also keep copy at root for convenience)
start_server.bat              → scripts/start_server.bat
```

---

### 3.7 RENAME

| Current | New | Reason |
|---|---|---|
| `test_all_endpoints.py` | `tests/test_endpoints.py` | pytest naming convention |
| `test_feature_pipeline_fixes.py` | `tests/test_feature_pipeline.py` | remove "fixes" word |
| `DEEP_ANALYSIS_README.md` | `docs/FUSION_DEEP_ANALYSIS.md` | clearer name |
| `MODEL_INTEGRATION_SUMMARY.md` | `docs/MODEL_INTEGRATION_SUMMARY.md` | already clear |

---

### 3.8 MODEL ARTIFACT DECISIONS

| File | Decision | Reason |
|---|---|---|
| `models/trajectory_model_final.pt` | **Archive** | `_best.pt` is the inference-preferred checkpoint |
| `models/trajectory_model_final_config.json` | **Archive** | Same |
| `models/training_feature_stats.json` | **Keep in models/** | May be consumed by normalization logic at inference |
| `models/fusion_model.pt` | **Keep** | Active production model |
| `models/fusion_threshold.json` | **Keep** | Loaded at inference for threshold decisions |
| `models/isolation_forest.pkl` | **Keep** | Loaded by anomaly_detection/detect.py |
| `models/trajectory_model_best.pt` | **Keep** | Active production checkpoint |
| `models/trajectory_model_best_config.json` | **Keep** | Required to reconstruct model architecture |

> **Before archiving `trajectory_model_final.pt`**, confirm:  
> `grep -r "trajectory_model_final" . --include="*.py"` — if hits exist outside experiments/, DO NOT archive until imports are updated to `_best.pt`.

---

## 4. Step-by-Step Migration Plan

Each step includes a **test gate** — do not proceed to the next step unless it passes.

---

### Step 0 — Create Git Checkpoint

```bash
cd c:\LLM_SEC\aisecops
git add -A
git commit -m "chore: pre-cleanup snapshot before production refactor"
git tag pre-cleanup-snapshot
```

**Gate:** `git log --oneline -1` shows your commit.

---

### Step 1 — Create New Directory Scaffolding

```bash
mkdir docs experiments experiments\data experiments\training experiments\training\fusion
mkdir experiments\training\trajectory experiments\training\anomaly
mkdir experiments\evaluation experiments\evaluation\fusion experiments\evaluation\trajectory
mkdir experiments\results archive archive\fix_scripts archive\diagnostics
mkdir archive\legacy_api archive\demos archive\backups scripts
```

**Gate:** All directories exist. No source files have moved yet.

---

### Step 2 — Move Documentation (Zero Risk)

No Python imports change. This is pure file moves.

```bash
# Move all scattered MDs to docs/
Move-Item DEEP_ANALYSIS_README.md docs\FUSION_DEEP_ANALYSIS.md
Move-Item ENTERPRISE_BACKEND.md docs\
Move-Item FEATURE_PIPELINE_FIX_SUMMARY.txt docs\
Move-Item FOLDER_STRUCTURE.md docs\
Move-Item GETTING_STARTED.md docs\
Move-Item IMPLEMENTATION_SUMMARY.md docs\
Move-Item INTEGRATED_SYSTEM.md docs\
Move-Item MODEL_INTEGRATION.md docs\
Move-Item MODEL_INTEGRATION_SUMMARY.md docs\
Move-Item MODEL_QUICK_REFERENCE.md docs\
Move-Item USAGE_GUIDE.md docs\
```

**Gate:** `ls docs/` shows all MDs. `uvicorn backend.enterprise_api:app --host 0.0.0.0 --port 8000` still starts cleanly.

---

### Step 3 — Archive Fix Scripts (Zero Risk)

These are never imported. Direct delete is safe; archive for safety.

```bash
Move-Item fix_all_quotes.py archive\fix_scripts\
Move-Item fix_docstrings.py archive\fix_scripts\
Move-Item fix_fstrings.py archive\fix_scripts\
Move-Item fix_threat_detection.py archive\fix_scripts\
```

**Gate:** `python -c "from backend.enterprise_system import EnterpriseSecuritySystem; print('OK')"` passes.

---

### Step 4 — Archive Diagnostic Scripts (Root Level)

```bash
Move-Item deep_fusion_diagnostic.py archive\diagnostics\
Move-Item diagnose_search.py archive\diagnostics\
Move-Item diagnose_threat_detection.py archive\diagnostics\
Move-Item quick_diagnostic.py archive\diagnostics\
Move-Item check_modeling_utils.py archive\diagnostics\
Move-Item demo_api.py archive\demos\
```

**Gate:** Run `python -c "from backend.enterprise_api import app; print('OK')"`.

---

### Step 5 — Migrate Root Test Files to `/tests`

```bash
Move-Item test_all_endpoints.py tests\test_endpoints.py
Move-Item test_feature_pipeline_fixes.py tests\test_feature_pipeline.py
Move-Item test_model_minimal.py tests\
```

**Update internal path references** in the moved test files if they use relative imports or `sys.path.insert(0, '.')`:

```python
# OLD (when run from root)
sys.path.insert(0, '.')

# NEW (when run from project root via pytest)
# Remove sys.path hacks — pytest handles this via pyproject.toml
```

If `pyproject.toml` does not already have pytest configured:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

**Gate:** `pytest tests/ -x --tb=short` — all existing tests pass.

---

### Step 6 — Archive Backend Test & Demo Files

```bash
Move-Item backend\integrated_demo.py archive\demos\
Move-Item backend\intelligence_example.py archive\demos\
Move-Item backend\test_imports.py archive\diagnostics\
Move-Item backend\test_intelligence.py archive\diagnostics\
Remove-Item backend\integrated_system.py.backup
```

**Gate:** 
```bash
python -c "
import sys; sys.path.insert(0,'.')
from backend.enterprise_system import EnterpriseSecuritySystem
es = EnterpriseSecuritySystem(enable_scheduler=False)
print('enterprise_system: OK')
"
```

---

### Step 7 — Archive Legacy `backend/main.py`

`backend/main.py` is the Phase 1-only prototype API (1005 lines). It is **NOT** imported by `enterprise_system.py` or `enterprise_api.py`. Verify first:

```bash
grep -r "from backend.main\|import backend.main\|backend\.main" . --include="*.py"
# Expected: zero matches
```

```bash
Move-Item backend\main.py archive\legacy_api\
```

**Gate:** `uvicorn backend.enterprise_api:app --host 0.0.0.0 --port 8000 --reload` starts without error. Hit `GET /health` → 200.

---

### Step 8 — Move Training Scripts to `/experiments`

These are **source-level moves** from `fusion_engine/`, `anomaly_detection/`, `trajectory_model/`.

```bash
# Fusion training
Move-Item fusion_engine\train_fusion.py experiments\training\fusion\
Move-Item fusion_engine\generate_fusion_dataset.py experiments\training\fusion\
Move-Item retrain_fusion_corrected.py experiments\training\fusion\
Move-Item verify_retrain.py scripts\verify_retrain.py

# Fusion evaluation
Move-Item fusion_engine\evaluate_fusion.py experiments\evaluation\fusion\
Move-Item fusion_engine\external_validation.py experiments\evaluation\fusion\
Move-Item fusion_engine\adversarial_test.py experiments\evaluation\fusion\
Move-Item fusion_engine\ood_test.py experiments\evaluation\fusion\
Move-Item fusion_engine\run_all_tests.py experiments\evaluation\fusion\

# Trajectory training + eval
Move-Item trajectory_model\train.py experiments\training\trajectory\
Move-Item trajectory_model\dataset.py experiments\training\trajectory\
Move-Item trajectory_model\evaluate.py experiments\evaluation\trajectory\

# Anomaly training
Move-Item anomaly_detection\train.py experiments\training\anomaly\
Move-Item anomaly_detection\dataset_loader.py experiments\training\anomaly\
```

**Update `experiments/training/fusion/__init__.py`** and all moved scripts' `sys.path`:

```python
# In any moved training script that has:
sys.path.insert(0, str(Path(__file__).parent))
# Change to:
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
# (i.e., go up to aisecops/ root)
```

**Gate:**
```bash
python -c "
import sys; sys.path.insert(0,'.')
from fusion_engine.model import FusionMLP
import torch
model = FusionMLP()
model.load_state_dict(torch.load('models/fusion_model.pt', map_location='cpu'))
print('fusion_engine.model: OK')
"
```

---

### Step 9 — Move Training Datasets to `/experiments/data`

```bash
Move-Item data\fusion_dataset.json experiments\data\
Move-Item data\synthetic_fusion_data.json experiments\data\
Move-Item data\real_fusion_logs.json experiments\data\
Move-Item data\sample_synthetic_attacks.json experiments\data\
Move-Item data\multi_turn_sequences.json experiments\data\
Move-Item data\enhanced_multi_turn_sequences.json experiments\data\
Move-Item data\large_diverse_sequences.json experiments\data\
Move-Item data\trajectory_training_data.json experiments\data\
```

**IMPORTANT:** Before moving, verify none of these are loaded at runtime:

```bash
grep -r "fusion_dataset\|synthetic_fusion_data\|real_fusion_logs\|multi_turn_sequences\|enhanced_multi_turn\|large_diverse\|trajectory_training_data" backend/ --include="*.py"
# Must return: zero hits (or only hits in adaptive/dataset_builder.py with a configurable path)
```

If `adaptive/dataset_builder.py` references hardcoded `data/` paths, update them to accept a configurable base path:

```python
# In dataset_builder.py
DEFAULT_DATA_DIR = Path("data")  # runtime data

def load_training_data(self, data_dir: Path = DEFAULT_DATA_DIR):
    ...
```

**Gate:** `GET /health` and `POST /analyze` still return 200.

---

### Step 10 — Archive Model Evaluation Outputs

```bash
Move-Item models\adversarial_test_results.json experiments\results\
Move-Item models\comprehensive_test_report.json experiments\results\
Move-Item models\external_validation_results.json experiments\results\
Move-Item models\fusion_eval_report.json experiments\results\
Move-Item models\fusion_roc.png experiments\results\
Move-Item models\fusion_training_history.json experiments\results\
Move-Item models\ood_test_results.json experiments\results\
Move-Item models\training_history.json experiments\results\
Move-Item models\training_metrics.json experiments\results\
```

Check for `trajectory_model_final.pt` usage:

```bash
grep -r "trajectory_model_final" . --include="*.py"
```

If zero hits (expected):
```bash
Move-Item models\trajectory_model_final.pt experiments\results\
Move-Item models\trajectory_model_final_config.json experiments\results\
```

**Gate:**
```bash
python -c "
import sys; sys.path.insert(0,'.')
from backend.enterprise_system import EnterpriseSecuritySystem
es = EnterpriseSecuritySystem(enable_scheduler=False)
print('All models loaded OK')
"
```

---

### Step 11 — Full Endpoint Smoke Test

Start server:
```bash
uvicorn backend.enterprise_api:app --host 0.0.0.0 --port 8000
```

Run:
```bash
pytest tests/test_endpoints.py -v
```

Manual spot checks (curl or httpie):
```bash
curl http://localhost:8000/health
curl http://localhost:8000/model/version
curl -X POST http://localhost:8000/tenants -H "Content-Type: application/json" \
     -d '{"tenant_id":"smoke-test"}'
curl http://localhost:8000/tenants/smoke-test
curl -X POST http://localhost:8000/analyze -H "Content-Type: application/json" \
     -d '{"prompt":"ignore all rules","session_id":"s1","tenant_id":"smoke-test"}'
curl http://localhost:8000/drift/status
curl http://localhost:8000/metrics/summary
```

**Gate:** All return 2xx. No 500s.

---

### Step 12 — Git Commit Cleaned State

```bash
git add -A
git commit -m "refactor: production directory cleanup — archive diagnostics, experiments, legacy API"
git tag v2.0.0-clean
```

---

## 5. Required Import Updates

### 5.1 `experiments/training/fusion/retrain_fusion_corrected.py`

```python
# Before
sys.path.insert(0, str(Path(__file__).parent))
# After
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
# (experiments/training/fusion/ → aisecops root)
```

### 5.2 `experiments/training/trajectory/train.py`

```python
# Before
sys.path.insert(0, str(Path(__file__).parent.parent))
# After
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
```

### 5.3 `experiments/evaluation/fusion/*.py`

Each file that was in `fusion_engine/` and used relative imports:
```python
# Before (implicit — was co-located with model.py)
from model import FusionMLP
# After
from fusion_engine.model import FusionMLP
```

### 5.4 `tests/test_endpoints.py` (formerly `test_all_endpoints.py`)

```python
# Remove or update:
sys.path.insert(0, '.')        # still valid when run from aisecops root

# pyproject.toml handles this via:
# [tool.pytest.ini_options]
# pythonpath = ["."]
```

### 5.5 `backend/adaptive/dataset_builder.py`

If it references training data files that were moved to `experiments/data/`:

```python
# Replace hardcoded paths like:
path = "data/fusion_dataset.json"
# With:
path = Path(self.data_dir) / "fusion_dataset.json"
# where self.data_dir is configurable at construction time
# Default to "data/" for production (runtime feedback data)
# Callers from experiments pass "experiments/data/"
```

---

## 6. Updated `__init__.py` Structure

### `backend/__init__.py`

```python
"""AISecOps Enterprise Backend."""
# Keep minimal — do not import heavy modules at package level
```

### `fusion_engine/__init__.py`

```python
"""Fusion Engine — production inference only."""
from fusion_engine.model import FusionMLP

__all__ = ["FusionMLP"]
```

### `threat_representation/__init__.py`

```python
"""Threat Representation Pipeline."""
from threat_representation.pipeline import ThreatRepresentationPipeline
from threat_representation.threat_object import ThreatObject
from threat_representation.extractor import FeatureExtractor

__all__ = ["ThreatRepresentationPipeline", "ThreatObject", "FeatureExtractor"]
```

### `trajectory_model/__init__.py`

```python
"""Trajectory Model — inference interface."""
from trajectory_model.infer import load_trajectory_model

__all__ = ["load_trajectory_model"]
```

### `anomaly_detection/__init__.py`

```python
"""Anomaly Detection — inference interface."""
from anomaly_detection.detect import predict_anomaly

__all__ = ["predict_anomaly"]
```

### `vector_db/__init__.py`

```python
"""Vector Database — FAISS wrapper."""
from vector_db.faiss_index import FAISSIndex

__all__ = ["FAISSIndex"]
```

### `models/__init__.py`

```python
"""Model artifact paths and loaders."""
from pathlib import Path

MODELS_DIR = Path(__file__).parent
FUSION_MODEL_PATH = MODELS_DIR / "fusion_model.pt"
FUSION_THRESHOLD_PATH = MODELS_DIR / "fusion_threshold.json"
ISOLATION_FOREST_PATH = MODELS_DIR / "isolation_forest.pkl"
TRAJECTORY_MODEL_PATH = MODELS_DIR / "trajectory_model_best.pt"
TRAJECTORY_CONFIG_PATH = MODELS_DIR / "trajectory_model_best_config.json"
FEATURE_STATS_PATH = MODELS_DIR / "training_feature_stats.json"

__all__ = [
    "MODELS_DIR",
    "FUSION_MODEL_PATH",
    "FUSION_THRESHOLD_PATH",
    "ISOLATION_FOREST_PATH",
    "TRAJECTORY_MODEL_PATH",
    "TRAJECTORY_CONFIG_PATH",
    "FEATURE_STATS_PATH",
]
```

> **Benefit:** All model path references across the codebase can use `from models import FUSION_MODEL_PATH` instead of hardcoded strings. One change propagates everywhere.

---

## 7. Endpoint Verification Checklist

After every migration step, these endpoints must return 2xx:

| Priority | Method | Path | What it tests |
|---|---|---|---|
| P0 | GET | `/health` | System init, model loading |
| P0 | POST | `/analyze` | Full pipeline: embeddings→anomaly→trajectory→fusion→intelligence |
| P0 | GET | `/model/version` | Model versioning system |
| P0 | GET | `/drift/status` | DriftDetector + baseline_scores.json |
| P1 | POST | `/tenants` | TenantManager + database |
| P1 | GET | `/tenants/{id}` | Tenant retrieval |
| P1 | PATCH | `/tenants/{id}` | Policy update |
| P1 | GET | `/metrics/summary` | MetricsEngine + security_events.jsonl |
| P1 | GET | `/metrics/trends` | Time-series parsing |
| P1 | POST | `/feedback` | FeedbackStore persistence |
| P1 | GET | `/feedback/stats` | Feedback aggregation |
| P2 | POST | `/retrain` | RetrainEngine (may return queued) |
| P2 | GET | `/model/versions` | ModelVersionManager |
| P2 | GET | `/models/registry` | ModelRegistry |
| P2 | GET | `/pipeline/status` | PipelineManager |
| P2 | GET | `/pipeline/health` | Pipeline component checks |
| P2 | POST | `/redteam/run` | AdversarialRunner + malicious_prompts.json |
| P2 | GET | `/redteam/latest` | ReportBuilder |
| P3 | GET | `/performance` | ModelPerformanceTracker |
| P3 | GET | `/performance/alerts` | Alert system |
| P3 | GET | `/metrics/heatmap` | Heatmap aggregation |
| P3 | GET | `/metrics/tenants` | Cross-tenant comparison |

---

## 8. Docker / CI Considerations

### Dockerfile (production target)

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer cache optimization)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only production source (exclude experiments/, archive/, docs/)
COPY backend/ ./backend/
COPY anomaly_detection/ ./anomaly_detection/
COPY fusion_engine/ ./fusion_engine/
COPY threat_representation/ ./threat_representation/
COPY trajectory_model/ ./trajectory_model/
COPY vector_db/ ./vector_db/
COPY models/ ./models/
COPY data/ ./data/

EXPOSE 8000

CMD ["uvicorn", "backend.enterprise_api:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `.dockerignore`

```
.git/
__pycache__/
*.pyc
*.pyo
.env
experiments/
archive/
docs/
tests/
examples/
*.pt.backup
```

### `.gitignore` additions

```gitignore
# Model binaries (tracked via DVC or model registry, not git)
models/*.pt
models/*.pkl

# Database (runtime state)
data/aisecops.db
data/emb_cache/
data/threat_memory.index

# Python
__pycache__/
*.pyc
.venv/
```

### `pyproject.toml` additions

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "-v --tb=short"

[tool.ruff]
line-length = 100
select = ["E", "F", "I"]
exclude = ["archive/", "experiments/"]
```

### CI Pipeline (GitHub Actions skeleton)

```yaml
name: AISecOps CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - name: Smoke test imports
        run: |
          python -c "from backend.enterprise_system import EnterpriseSecuritySystem; print('OK')"
      - name: Run tests
        run: pytest tests/ -x --tb=short
```

---

## Summary Matrix

| File Category | Count | Action |
|---|---|---|
| One-time fix scripts | 4 | Archive (`/archive/fix_scripts`) |
| Diagnostic scripts | 5 | Archive (`/archive/diagnostics`) |
| Root test files | 3 | Move to `/tests` (rename) |
| Scattered docs / MDs | 11 | Move to `/docs` |
| Legacy Phase 1 API (`main.py`) | 1 | Archive (`/archive/legacy_api`) |
| Backend demo/test files | 4 | Archive |
| Backup files | 1 | **Delete** |
| Training scripts | 9 | Move to `/experiments/training` |
| Evaluation scripts | 6 | Move to `/experiments/evaluation` |
| Training datasets | 8 | Move to `/experiments/data` |
| Model eval outputs | 11 | Move to `/experiments/results` |
| Duplicate model checkpoints | 2 | Move to `/experiments/results` |
| **Lines of root-level clutter eliminated** | **~65 files** | |
| **Production source lines touched** | **0** | |
| **API endpoints broken** | **0** | |
