# MLflow tracking server + model registry, with proxied artifact storage.
# Artifacts and the SQLite database live in the /mlflow volume.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MLFLOW_DISABLE_AGENT_HINT=1
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

RUN useradd --create-home --uid 1000 farecast && mkdir -p /mlflow && chown farecast /mlflow
USER farecast
VOLUME /mlflow
EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=5 \
  CMD curl -fs http://localhost:5000/health || exit 1

# --serve-artifacts: clients upload/download artifacts through the server (no shared disk).
# --allowed-hosts: MLflow rejects unknown Host headers; containers reach it as "mlflow:5000".
# --expose-prometheus: serves /metrics for Prometheus.
# No CORS origins: browsers only follow links to MLflow, they never call its API.
CMD mlflow server \
    --backend-store-uri sqlite:////mlflow/mlflow.db \
    --artifacts-destination /mlflow/artifacts \
    --serve-artifacts \
    --host 0.0.0.0 --port 5000 \
    --allowed-hosts "mlflow,mlflow:5000,localhost,localhost:5000,127.0.0.1,127.0.0.1:5000" \
    --expose-prometheus /mlflow/prometheus
