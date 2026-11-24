"""Access to params.yaml and project paths.

All stages read their settings from params.yaml through this module, so DVC can
track exactly which parameters each stage used.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from farecast.exceptions import ConfigError

PROJECT_ROOT = Path(os.environ.get("FARECAST_PROJECT_ROOT", Path.cwd()))
PARAMS_PATH = PROJECT_ROOT / "params.yaml"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Load params.yaml and return it as a nested dictionary.

    Raises:
        ConfigError: if the file is missing or is not valid YAML.
    """
    params_path = Path(path) if path else PARAMS_PATH
    if not params_path.exists():
        raise ConfigError(f"Parameter file not found: {params_path}")
    try:
        with open(params_path) as f:
            params = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {params_path}: {exc}") from exc
    if not isinstance(params, dict):
        raise ConfigError(f"{params_path} must contain a mapping at the top level")
    return params


def require(params: dict[str, Any], dotted_key: str) -> Any:
    """Return params[a][b][c] for a dotted key "a.b.c", with a clear error if missing."""
    node: Any = params
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"Missing parameter '{dotted_key}' in params.yaml")
        node = node[part]
    return node


def resolve(path: str | Path) -> Path:
    """Resolve a path from params.yaml relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed and return it."""
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
