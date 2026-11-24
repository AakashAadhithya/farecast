# FareCast backend (FastAPI). Small image: no ML libraries.
# Multi-stage build (DA3408 Module 3): the builder stage installs the packages into a
# virtual environment; the runtime stage copies only that environment onto a clean slim
# image and runs as a non-root user.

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
    BACKEND_DATA_DIR=/data \
    PROJECT_DIR=/project \
    METRICS_PORT=18000
COPY --from=builder /opt/venv /opt/venv
# Unprivileged user; /data holds the SQLite database (a Docker volume).
RUN useradd --create-home --uid 1000 farecast && mkdir -p /data && chown farecast /data
WORKDIR /app
COPY farecast_api ./farecast_api
USER farecast

EXPOSE 8000 18000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" || exit 1

# One worker: the SQLite store and the metrics registry live in this process.
CMD ["uvicorn", "farecast_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
