// Runtime configuration. In Docker this file is regenerated at container start from
// environment variables (see frontend/docker-entrypoint.d/40-farecast-config.sh).
// API_BASE_URL "" means "same origin": nginx forwards /api/ to the backend.
window.FARECAST_CONFIG = {
  API_BASE_URL: "http://localhost:8000",
  GRAFANA_URL: "http://localhost:3000",
  MLFLOW_URL: "http://localhost:5000",
  PROMETHEUS_URL: "http://localhost:9090",
};
