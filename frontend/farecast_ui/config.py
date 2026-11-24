"""Addresses the app needs, all from environment variables (12-factor style).

BACKEND_URL is used by the app's server process to call the REST API (inside Docker:
http://backend:8000). The other addresses are opened by the rider's or operator's
browser, so they must be reachable from there (on the VM: http://localhost:...).
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MANUAL = Path(__file__).resolve().parents[2] / "docs" / "user_manual.md"


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default).rstrip("/")


BACKEND_URL = _env("BACKEND_URL", "http://localhost:8000")
BACKEND_PUBLIC_URL = _env("BACKEND_PUBLIC_URL", "http://localhost:8000")
GRAFANA_URL = _env("GRAFANA_URL", "http://localhost:3000")
MLFLOW_URL = _env("MLFLOW_URL", "http://localhost:5000")
PROMETHEUS_URL = _env("PROMETHEUS_URL", "http://localhost:9090")
MANUAL_PATH = Path(os.environ.get("MANUAL_PATH", str(DEFAULT_MANUAL)))
REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "15"))
# True when the app itself is served over HTTPS (see frontend/start.sh).
FRONTEND_TLS = os.environ.get("FRONTEND_TLS", "false").strip().lower() == "true"
