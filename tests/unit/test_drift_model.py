"""Unit tests: the drift stage scores the model in service (registry faked)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from mlflow.exceptions import MlflowException

from farecast.exceptions import RegistryError
from farecast.monitoring import drift


class FakeClient:
    def __init__(self, version=None, error=None):
        self.version, self.error = version, error

    def get_model_version_by_alias(self, name, alias):
        if self.error:
            raise self.error
        return self.version


def test_u28_drift_scores_the_champion_with_its_own_test_mae():
    loaded = []
    champion = SimpleNamespace(
        version="3", tags={"test_fare_mae": "2.9", "test_duration_mae": "4.1"}
    )
    model, test_metrics, info = drift.monitored_model(
        FakeClient(champion), "farecast", "champion", load=lambda uri: loaded.append(uri) or "m"
    )
    assert model == "m" and loaded == ["models:/farecast/3"]  # pinned to the resolved version
    assert test_metrics == {"fare": {"mae": 2.9}, "duration": {"mae": 4.1}}
    assert info == {
        "model_source": "models:/farecast@champion",
        "champion_version": "3",
        "model_version": "3",
    }


def test_u29_no_champion_falls_back_to_the_local_model(tmp_path, monkeypatch):
    (tmp_path / "metrics.json").write_text(
        json.dumps({"fare": {"mae": 3.0}, "duration": {"mae": 4.0}, "model_version": "1"})
    )
    monkeypatch.setattr(drift, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(drift, "MODELS_DIR", tmp_path / "models")
    loaded = []
    missing = MlflowException("Registered model alias champion not found.")
    _, test_metrics, info = drift.monitored_model(
        FakeClient(error=missing), "farecast", "champion", load=lambda uri: loaded.append(uri)
    )
    assert loaded == [str(tmp_path / "models" / "farecast_model")]
    assert test_metrics["fare"]["mae"] == 3.0
    assert info["champion_version"] is None and "local" in info["model_source"]


def test_u30_registry_outage_is_an_error_not_a_fallback():
    down = MlflowException("API request to http://localhost:5000 failed: connection refused")
    with pytest.raises(RegistryError):
        drift.monitored_model(FakeClient(error=down), "farecast", "champion", load=lambda u: None)
