"""Backend configuration, read from environment variables (12-factor style).

Every address is configurable, which is what keeps the frontend, backend and model
server loosely coupled: moving a service only means changing an environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """All runtime settings of the backend."""

    model_server_url: str = field(
        default_factory=lambda: os.environ.get("MODEL_SERVER_URL", "http://localhost:5001")
    )
    mlflow_url: str = field(
        default_factory=lambda: os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    )
    model_name: str = field(default_factory=lambda: os.environ.get("MODEL_NAME", "farecast"))
    champion_alias: str = field(default_factory=lambda: os.environ.get("MODEL_ALIAS", "champion"))
    previous_alias: str = field(
        default_factory=lambda: os.environ.get("PREVIOUS_ALIAS", "previous")
    )
    project_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("PROJECT_DIR", ".")).resolve()
    )
    data_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("BACKEND_DATA_DIR", "backend_data")).resolve()
    )
    api_key: str = field(default_factory=lambda: os.environ.get("FARECAST_API_KEY", "change-me"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()
        )
    )
    model_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("MODEL_TIMEOUT_S", "5"))
    )
    auto_retrain: bool = field(default_factory=lambda: _bool("AUTO_RETRAIN", True))
    live_mae_window: int = field(
        default_factory=lambda: int(os.environ.get("LIVE_MAE_WINDOW", "200"))
    )
    # Prometheus metrics are served on their own port (0 disables the server, e.g. in tests).
    metrics_port: int = field(default_factory=lambda: int(os.environ.get("METRICS_PORT", "18000")))

    @property
    def reports_dir(self) -> Path:
        return self.project_dir / "reports"

    @property
    def zones_csv(self) -> Path:
        return self.project_dir / "data" / "raw" / "taxi_zone_lookup.csv"

    @property
    def database_path(self) -> Path:
        return self.data_dir / "farecast.db"


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process."""
    return Settings()
