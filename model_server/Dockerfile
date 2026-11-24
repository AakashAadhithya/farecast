# FareCast model server: `mlflow models serve` for the @champion model, under a
# supervisor that hot-swaps the model when the champion alias changes and smoke-tests it.
# Multi-stage build (DA3408 Module 3): the builder stage installs the packages into a
# virtual environment; the runtime stage copies only that environment onto a clean slim
# image (plus the OpenMP runtime LightGBM needs) and runs as a non-root user.

FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    MLFLOW_DISABLE_AGENT_HINT=1
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/venv /opt/venv
RUN useradd --create-home --uid 1000 farecast
WORKDIR /app
COPY serve.py .
USER farecast

EXPOSE 5001 8001
HEALTHCHECK --interval=20s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/metrics')" || exit 1
CMD ["python", "serve.py"]
