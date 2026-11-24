# FareCast model server: `mlflow models serve` for the @champion model, under a
# supervisor that hot-swaps the model when the champion alias changes.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY serve.py .

RUN useradd --create-home --uid 1000 farecast
USER farecast

EXPOSE 5001 8001
HEALTHCHECK --interval=20s --timeout=3s --start-period=30s --retries=3 \
  CMD curl -fs http://localhost:8001/metrics > /dev/null || exit 1
CMD ["python", "serve.py"]
