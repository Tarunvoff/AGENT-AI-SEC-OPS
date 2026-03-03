#!/usr/bin/env bash
# =============================================================================
# Download production model files from GitHub Releases.
#
# Usage:
#   bash scripts/download_models.sh
#
# Set MODELS_BASE_URL to wherever you uploaded the .pt / .pkl files.
# Easiest option: upload them as assets to a GitHub Release, then paste the
# direct download URL below.
#
# Example (GitHub Release):
#   MODELS_BASE_URL="https://github.com/Tarunvoff/LLM-FIREWALL/releases/download/v1.0.0"
# =============================================================================

set -e

MODELS_BASE_URL="${MODELS_BASE_URL:-https://github.com/Tarunvoff/LLM-FIREWALL/releases/download/v1.0.0}"
MODELS_DIR="$(dirname "$0")/../models"

mkdir -p "$MODELS_DIR"

FILES=(
    "trajectory_model_best.pt"
    "trajectory_model_best_config.json"
    "isolation_forest.pkl"
    "fusion_model.pt"
    "fusion_threshold.json"
    "training_feature_stats.json"
)

for FILE in "${FILES[@]}"; do
    TARGET="$MODELS_DIR/$FILE"
    if [ -f "$TARGET" ]; then
        echo "  [skip] $FILE already exists"
    else
        echo "  [download] $FILE ..."
        curl -fSL "$MODELS_BASE_URL/$FILE" -o "$TARGET"
        echo "  [ok] $FILE"
    fi
done

echo ""
echo "All model files ready in $MODELS_DIR"
