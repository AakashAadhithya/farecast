# FareCast web app (Streamlit). Multi-stage build (DA3408 Module 3):
# the builder stage installs the packages into a virtual environment, the runtime stage
# copies only that environment onto a clean slim image and runs as a non-root user.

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
    BACKEND_URL=http://backend:8000 \
    BACKEND_PUBLIC_URL=http://localhost:8000 \
    GRAFANA_URL=http://localhost:3000 \
    MLFLOW_URL=http://localhost:5000 \
    PROMETHEUS_URL=http://localhost:9090 \
    MANUAL_PATH=/app/docs/user_manual.md
COPY --from=builder /opt/venv /opt/venv
RUN useradd --create-home --uid 1000 farecast
WORKDIR /app
COPY app.py ./
COPY farecast_ui ./farecast_ui
COPY views ./views
COPY .streamlit ./.streamlit
# The "How to use" page shows the user manual (build context "docs", see docker-compose.yml).
COPY --from=docs user_manual.md ./docs/user_manual.md
USER farecast

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app.py"]
