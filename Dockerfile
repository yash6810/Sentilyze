# Sentilyze v5.0 — Lean Production Container (Web UI or FastAPI REST API)
# Set SERVICE_MODE=api for FastAPI (port 8000) or SERVICE_MODE=web for NiceGUI (port 8502)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOST=0.0.0.0 \
    PORT=8502 \
    SERVICE_MODE=web

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8502

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'if [ "$SERVICE_MODE" = "api" ]; then curl -fsS http://127.0.0.1:${PORT}/health || exit 1; else curl -fsS http://127.0.0.1:${PORT}/ || exit 1; fi'

CMD sh -c 'if [ "$SERVICE_MODE" = "api" ]; then exec uvicorn api:app --host 0.0.0.0 --port ${PORT}; else exec python web_app.py; fi'
