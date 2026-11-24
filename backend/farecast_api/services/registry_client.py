"""Read and update the MLflow Model Registry through MLflow's REST API.

Using plain REST (instead of the mlflow Python package) keeps the backend image small and
independent of the training stack.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from farecast_api.errors import ConflictError, RegistryUnavailableError
from farecast_api.logging_config import configure_logging

logger = configure_logging()
CACHE_SECONDS = 15


class RegistryClient:
    """Lookup of model versions by alias (short cache) and by training run (cached for good,
    because a run's version never changes), plus alias-based rollback."""

    def __init__(self, mlflow_url: str, model_name: str, champion_alias: str, previous_alias: str):
        self.api = mlflow_url.rstrip("/") + "/api/2.0/mlflow"
        self.model_name = model_name
        self.champion_alias = champion_alias
        self.previous_alias = previous_alias
        self._cache: dict[str, tuple[float, dict | None]] = {}
        self._run_versions: dict[str, str] = {}

    def _get_alias(self, alias: str) -> dict[str, Any] | None:
        resp = requests.get(
            f"{self.api}/registered-models/alias",
            params={"name": self.model_name, "alias": alias},
            timeout=5,
        )
        # MLflow answers 404 or 400 "alias ... not found" when the alias is not set yet.
        if resp.status_code == 404 or (
            resp.status_code == 400 and "not found" in resp.text.lower()
        ):
            return None
        resp.raise_for_status()
        return resp.json().get("model_version")

    def version_for(self, alias: str, use_cache: bool = True) -> dict[str, Any] | None:
        """Model version holding ``alias`` (None if unset). Raises RegistryUnavailableError."""
        now = time.monotonic()
        cached = self._cache.get(alias)
        if use_cache and cached and now - cached[0] < CACHE_SECONDS:
            return cached[1]
        try:
            version = self._get_alias(alias)
        except requests.RequestException as exc:
            raise RegistryUnavailableError(
                "MLflow model registry is unreachable", str(exc)
            ) from exc
        self._cache[alias] = (now, version)
        return version

    def version_for_run(self, run_id: str | None) -> str | None:
        """Registry version that was logged by training run ``run_id`` (None if unknown).

        Uses ``GET model-versions/search?filter=run_id='...'``. Never raises: traceability
        must not break predictions when the registry is briefly unreachable.
        """
        if not run_id:
            return None
        if run_id in self._run_versions:
            return self._run_versions[run_id]
        try:
            resp = requests.get(
                f"{self.api}/model-versions/search",
                params={"filter": f"run_id='{run_id}'"},
                timeout=5,
            )
            resp.raise_for_status()
            versions = [
                v for v in resp.json().get("model_versions", []) if v.get("name") == self.model_name
            ]
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Could not look up the version of run %s: %s", run_id, exc)
            return None
        if not versions:
            return None
        version = str(max(int(v["version"]) for v in versions))
        self._run_versions[run_id] = version
        return version

    def champion_version(self) -> str | None:
        """Version number of the champion, or None if unknown (never raises)."""
        try:
            v = self.version_for(self.champion_alias)
            return str(v["version"]) if v else None
        except RegistryUnavailableError:
            return None

    def _set_alias(self, alias: str, version: str) -> None:
        resp = requests.post(
            f"{self.api}/registered-models/alias",
            json={"name": self.model_name, "alias": alias, "version": str(version)},
            timeout=5,
        )
        resp.raise_for_status()

    def rollback(self) -> dict[str, str]:
        """Swap @champion and @previous: the previous version serves again.

        The model server notices the alias change within its polling interval and reloads.
        """
        champion = self.version_for(self.champion_alias, use_cache=False)
        previous = self.version_for(self.previous_alias, use_cache=False)
        if not previous:
            raise ConflictError("No previous model version to roll back to")
        if not champion:
            raise ConflictError("No champion model is set")
        try:
            self._set_alias(self.champion_alias, previous["version"])
            self._set_alias(self.previous_alias, champion["version"])
        except requests.RequestException as exc:
            raise RegistryUnavailableError("Could not update registry aliases", str(exc)) from exc
        self._cache.clear()
        logger.warning("Rolled back: champion v%s -> v%s", champion["version"], previous["version"])
        return {"champion": str(previous["version"]), "previous": str(champion["version"])}
