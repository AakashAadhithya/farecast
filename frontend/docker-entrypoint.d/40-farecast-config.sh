#!/bin/sh
# Writes config.js from environment variables when the container starts, so the same
# image can point at any backend (API_BASE_URL) and tool addresses without rebuilding.
set -eu
cat > /usr/share/nginx/html/config.js <<CONFIG
window.FARECAST_CONFIG = {
  API_BASE_URL: "${API_BASE_URL:-}",
  GRAFANA_URL: "${GRAFANA_URL:-}",
  MLFLOW_URL: "${MLFLOW_URL:-}",
  PROMETHEUS_URL: "${PROMETHEUS_URL:-}",
};
CONFIG
echo "farecast: wrote config.js (API_BASE_URL='${API_BASE_URL:-}')"
