# FareCast web app (Streamlit). Multi-stage build (DA3408 Module 3):
# the builder stage installs the packages into a virtual environment and creates a
# self-signed certificate; the runtime stage copies only those onto a clean slim image and
# runs as a non-root user. FRONTEND_TLS=true serves HTTPS with that certificate.

FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends openssl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir /certs \
    && openssl req -x509 -nodes -newkey rsa:2048 -days 825 -subj "/CN=localhost" \
       -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" \
       -keyout /certs/farecast.key -out /certs/farecast.crt

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    BACKEND_URL=http://backend:8000 \
    BACKEND_PUBLIC_URL=http://localhost:8000 \
    GRAFANA_URL=http://localhost:3000 \
    MLFLOW_URL=http://localhost:5000 \
    PROMETHEUS_URL=http://localhost:9090 \
    MANUAL_PATH=/app/docs/user_manual.md \
    FRONTEND_TLS=false
COPY --from=builder /opt/venv /opt/venv
RUN useradd --create-home --uid 1000 farecast
WORKDIR /app
COPY app.py ./
COPY farecast_ui ./farecast_ui
COPY views ./views
COPY .streamlit ./.streamlit
COPY start.sh healthcheck.py ./
COPY --from=builder --chown=farecast /certs ./certs
# The "How to use" page shows the user manual (build context "docs", see docker-compose.yml).
COPY --from=docs user_manual.md ./docs/user_manual.md
USER farecast

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python healthcheck.py || exit 1
CMD ["sh", "start.sh"]
