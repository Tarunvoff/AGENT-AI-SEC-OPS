FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code (models/ excluded via .dockerignore)
COPY backend/ ./backend/
COPY anomaly_detection/ ./anomaly_detection/
COPY fusion_engine/ ./fusion_engine/
COPY threat_representation/ ./threat_representation/
COPY trajectory_model/ ./trajectory_model/
COPY vector_db/ ./vector_db/
COPY models/ ./models/

# Runtime data dirs
RUN mkdir -p data/emb_cache data/redteam_reports data/tenants

EXPOSE 8000

CMD ["uvicorn", "backend.enterprise_api:app", "--host", "0.0.0.0", "--port", "8000"]
