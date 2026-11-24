# FareCast backend (FastAPI). Small image: no ML libraries.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY farecast_api ./farecast_api

# Run as an unprivileged user; /data holds the SQLite database (a Docker volume).
RUN useradd --create-home --uid 1000 farecast && mkdir -p /data && chown farecast /data
USER farecast

ENV BACKEND_DATA_DIR=/data PROJECT_DIR=/project
EXPOSE 8000 18000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/')" || exit 1

# One worker: the SQLite store and the metrics registry live in this process.
CMD ["uvicorn", "farecast_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
