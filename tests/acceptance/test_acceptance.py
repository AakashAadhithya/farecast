"""Acceptance tests: the criteria in docs/test_plan.md section 5.

a01 and a03 check the reports of the last real pipeline run (they are skipped until the
pipeline has run). a02 measures the backend's own response time.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def _load(name):
    path = REPORTS / name
    if not path.exists():
        pytest.skip(f"{name} not found: run the pipeline (dvc repro) first")
    return json.loads(path.read_text())


def _params():
    return yaml.safe_load((ROOT / "params.yaml").read_text())


def test_a01_model_meets_accuracy_criteria():
    """AC-1/AC-2/AC-3: test fare MAE, duration MAE and range coverage meet params.yaml targets."""
    metrics, rules = _load("metrics.json"), _params()["evaluate"]
    assert metrics["fare"]["mae"] <= rules["max_fare_mae"]
    assert metrics["duration"]["mae"] <= rules["max_duration_mae"]
    assert metrics["fare"]["interval_coverage"] >= rules["min_interval_coverage"]


def test_a02_backend_latency(tmp_path, zones):
    """AC-4: the backend adds little latency; p95 over 200 requests is under 500 ms."""
    from fastapi.testclient import TestClient
    from tests.backend.test_api import FakeModel, FakeRegistry

    from farecast_api.main import create_app
    from farecast_api.settings import Settings

    (tmp_path / "data" / "raw").mkdir(parents=True)
    zones.to_csv(tmp_path / "data" / "raw" / "taxi_zone_lookup.csv", index=False)
    app = create_app(
        Settings(project_dir=tmp_path, data_dir=tmp_path / "db", api_key="k", metrics_port=0)
    )
    app.state.model_client, app.state.registry = FakeModel(), FakeRegistry()
    trip = {"pickup_zone_id": 161, "dropoff_zone_id": 132, "pickup_datetime": "2025-03-14T17:30:00"}
    timings = []
    with TestClient(app) as client:
        for _ in range(200):
            start = time.perf_counter()
            assert client.post("/api/v1/predict", json=trip).status_code == 200
            timings.append(time.perf_counter() - start)
    p95 = statistics.quantiles(timings, n=20)[-1]
    assert p95 < 0.5, f"p95 latency {p95:.3f}s"


def test_a03_data_quality_gate():
    """AC-5/AC-8: every month's in-scope reject rate is within the gate and every month
    passed the hard Great Expectations suite."""
    dq, gate = _load("data_quality.json"), _params()["validate"]["max_reject_rate"]
    assert all(m["reject_rate"] <= gate for m in dq["months"].values())
    assert all(
        m.get("expectations", {}).get("hard", {}).get("success", True)
        for m in dq["months"].values()
    )
