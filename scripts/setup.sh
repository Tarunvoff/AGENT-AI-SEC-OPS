#!/usr/bin/env bash
# =============================================================================
# setup.sh — AISecOps One-Command Setup
# =============================================================================
# Usage:
#   bash scripts/setup.sh
#
# What this script does:
#   1. Installs Python dependencies
#   2. Downloads required ML models from HuggingFace
#   3. Pulls the default Ollama LLM
#   4. Prepares vector database directories
# =============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

# ── colour helpers ────────────────────────────────────────────────────────────
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'  # No Colour

info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

echo ""
echo "================================================================"
echo "  AISecOps — Setup"
echo "================================================================"
echo ""

# ── Step 1: Python dependencies ───────────────────────────────────────────────
info "Step 1/4 — Installing Python dependencies…"
pip install --upgrade pip -q
pip install -r requirements.txt -q
info "Python dependencies installed."

# ── Step 2: Download ML models ────────────────────────────────────────────────
info "Step 2/4 — Downloading ML models (HuggingFace)…"
python scripts/download_models.py
info "ML models ready."

# ── Step 3: Pull Ollama LLM ────────────────────────────────────────────────────
info "Step 3/4 — Pulling LLaMA 3 8B via Ollama…"
if command -v ollama &> /dev/null; then
    ollama pull llama3:8b
    info "Ollama model pulled successfully."
else
    warn "Ollama not found. Install from https://ollama.com, then run: ollama pull llama3:8b"
fi

# ── Step 4: Prepare data directories ─────────────────────────────────────────
info "Step 4/4 — Preparing data directories…"
mkdir -p data/emb_cache data/redteam_reports data/tenants
info "Data directories ready."

# ── Copy .env if missing ──────────────────────────────────────────────────────
if [ ! -f ".env" ]; then
    if [ -f ".env.example" ]; then
        cp .env.example .env
        warn ".env created from .env.example — update HF_TOKEN and other secrets before production use."
    fi
fi

echo ""
echo "================================================================"
echo "  Setup complete!"
echo ""
echo "  Start backend:   uvicorn backend.enterprise_api:app --reload"
echo "  Start frontend:  cd dashboard && npm run dev"
echo "  Or use Docker:   docker-compose up"
echo "================================================================"
echo ""
