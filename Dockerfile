# Stage 1: Build React + Vite frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python runtime serving FastAPI + built frontend
FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/backend/models/model.joblib \
    METRICS_PATH=/app/backend/models/metrics.json \
    SYMPTOMS_PATH=/app/backend/data/processed/symptoms.json \
    FRONTEND_DIST_DIR=/app/frontend/dist \
    DATABASE_URL=sqlite:////app/data/healthtrack.db

RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

COPY backend/pyproject.toml /app/backend/pyproject.toml
COPY backend/healthtrack /app/backend/healthtrack
COPY backend/models /app/backend/models
COPY backend/data/processed/symptoms.json /app/backend/data/processed/symptoms.json
COPY backend/data/processed/diseases.json /app/backend/data/processed/diseases.json
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

RUN pip install --no-cache-dir /app/backend \
    && mkdir -p /app/data \
    && chown -R appuser:appgroup /app

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"

CMD ["uvicorn", "healthtrack.main:app", "--host", "0.0.0.0", "--port", "8000"]
