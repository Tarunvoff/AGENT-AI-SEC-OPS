# =============================================================================
# AISecOps — Backend (FastAPI)
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code (large model binaries excluded via .dockerignore)
COPY backend/ ./backend/
COPY anomaly_detection/ ./anomaly_detection/
COPY fusion_engine/ ./fusion_engine/
COPY threat_representation/ ./threat_representation/
COPY trajectory_model/ ./trajectory_model/
COPY vector_db/ ./vector_db/
COPY models/ ./models/
COPY scripts/ ./scripts/

# Runtime data dirs
RUN mkdir -p data/emb_cache data/redteam_reports data/tenants

# Download ML models at build time (skip if already present via volume)
RUN python scripts/download_models.py || echo "Model download deferred — mount a models/ volume."

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.enterprise_api:app", "--host", "0.0.0.0", "--port", "8000"]
