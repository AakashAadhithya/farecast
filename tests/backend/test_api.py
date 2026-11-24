"""Backend tests: every endpoint, error handling and security, with fake dependencies.

The model server and the MLflow registry are replaced by in-memory fakes, so these tests
check the backend on its own (its contract with the other blocks is tested separately).
"""

from __future__ import annotations

import json

import pytest
import requests
from fastapi.testclient import TestClient

from farecast_api.errors import ModelUnavailableError
from farecast_api.main import create_app
from farecast_api.services.model_client import ModelClient
from farecast_api.settings import Settings

API_KEY = "test-key"


class FakeModel:
    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.calls = []

    def ping(self):
        return self.fail is None

    def predict(self, records, explain=True):
        self.calls.append(records)
        if self.fail:
            raise self.fail
        return [
            {
                "fare_estimate": 52.3,
                "fare_low": 47.0,
                "fare_high": 60.1,
                "duration_estimate": 41.0,
                "duration_low": 33.0,
                "duration_high": 52.0,
                "fare_baseline": 21.5,
                "model_run_id": "r3",
                "explanation": json.dumps(
                    [
                        {"factor": "Route and distance", "impact": 27.1},
                        {"factor": "Time of day", "impact": 3.7},
                    ]
                ),
            }
            for _ in records
        ]


class FakeRegistry:
    def __init__(self):
        self.champion, self.previous = {"version": "3", "run_id": "r3", "tags": []}, {
            "version": "2",
            "tags": [],
        }

    def version_for(self, alias, use_cache=True):
        return self.champion if alias == "champion" else self.previous

    def champion_version(self):
        return self.champion["version"]

    def version_for_run(self, run_id):
        return {"r3": "3", "r2": "2"}.get(run_id)

    def rollback(self):
        self.champion, self.previous = self.previous, self.champion
        return {"champion": self.champion["version"], "previous": self.previous["version"]}


@pytest.fixture
def project(tmp_path, zones):
    (tmp_path / "data" / "raw").mkdir(parents=True)
    zones.to_csv(tmp_path / "data" / "raw" / "taxi_zone_lookup.csv", index=False)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "drift.json").write_text(
        json.dumps(
            {
                "drift_detected": True,
                "feature_psi": {"pickup_hour": 0.31},
                "target_ks": {"fare": 0.12},
                "performance": {"fare": {"mae_increase": 0.2}},
            }
        )
    )
    (tmp_path / "reports" / "data_quality.json").write_text(
        json.dumps(
            {
                "months": {
                    "2024-01": {"out_of_scope_share": 0.0473, "reject_rate": 0.06},
                    "2025-03": {"out_of_scope_share": 0.2211, "reject_rate": 0.08},
                }
            }
        )
    )
    (tmp_path / "reports" / "metrics.json").write_text(
        json.dumps({"fare": {"mae": 3.1}, "duration": {"mae": 4.2}})
    )
    (tmp_path / "reports" / "pipeline_runs.jsonl").write_text(
        json.dumps(
            {
                "stage": "validate",
                "status": "success",
                "duration_s": 10,
                "rows_in": 1000,
                "throughput_rows_per_s": 100.0,
                "ended_at": "2026-01-01T00:00:00+00:00",
            }
        )
        + "\n"
    )
    (tmp_path / "dvc.yaml").write_text(
        "stages:\n  validate:\n    cmd: x\n    outs: [data/interim/trips]\n"
        "  featurize:\n    cmd: y\n    deps: [data/interim/trips]\n    outs: [data/processed/train.parquet]\n"
    )
    (tmp_path / "params.yaml").write_text(
        'data:\n  train_months: ["2024-01"]\n  incoming_month: "2024-01"\n  available_months: ["2024-01", "2025-01"]\n'
    )
    return tmp_path


@pytest.fixture
def client(project, tmp_path):
    settings = Settings(
        project_dir=project, data_dir=tmp_path / "db", api_key=API_KEY, metrics_port=0
    )
    app = create_app(settings)
    app.state.model_client = FakeModel()
    app.state.registry = FakeRegistry()
    with TestClient(app) as c:
        yield c


TRIP = {
    "pickup_zone_id": 161,
    "dropoff_zone_id": 132,
    "pickup_datetime": "2025-03-14T17:30:00",
    "passenger_count": 1,
}
ADMIN = {"X-API-Key": API_KEY}


def test_b01_health(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok" and body["model_server"] == "up"


def test_b02_zones_listed_without_unknown(client):
    zones = client.get("/api/v1/zones").json()
    ids = {z["id"] for z in zones}
    assert 132 in ids and 264 not in ids and 265 not in ids
    assert {"id", "name", "borough"} <= set(zones[0])


def test_b03_predict_returns_estimate_and_explanation(client):
    resp = client.post("/api/v1/predict", json=TRIP)
    assert resp.status_code == 200
    body = resp.json()
    assert body["fare"] == {"estimate": 52.3, "low": 47.0, "high": 60.1}
    assert body["explanation"][0]["factor"] == "Route and distance"
    assert body["model_version"] == "3" and body["dropoff_zone"].startswith("JFK")
    assert body["model_run_id"] == "r3"
    assert resp.headers["X-Request-ID"]


def test_b04_predict_sends_local_time_to_model(client):
    client.post("/api/v1/predict", json={**TRIP, "pickup_datetime": "2025-03-14T21:30:00Z"})
    sent = client.app.state.model_client.calls[-1][0]
    assert sent["pickup_datetime"] == "2025-03-14T17:30:00"


@pytest.mark.parametrize(
    "change, field",
    [
        ({"pickup_zone_id": 999}, "pickup_zone_id"),
        ({"passenger_count": 9}, "passenger_count"),
        ({"pickup_datetime": "not-a-date"}, "pickup_datetime"),
        ({"pickup_datetime": "1999-01-01T10:00:00"}, "pickup_datetime"),
    ],
)
def test_b05_invalid_input_rejected(client, change, field):
    resp = client.post("/api/v1/predict", json={**TRIP, **change})
    assert resp.status_code == 422
    assert resp.json()["error"] == "invalid_input" and field in resp.json()["detail"]


def test_b06_model_down_gives_friendly_503(client):
    client.app.state.model_client = FakeModel(
        fail=ModelUnavailableError("The prediction service is starting up")
    )
    resp = client.post("/api/v1/predict", json=TRIP)
    assert resp.status_code == 503 and "starting up" in resp.json()["message"]


def test_b07_feedback_updates_live_mae(client):
    pid = client.post("/api/v1/predict", json=TRIP).json()["prediction_id"]
    body = client.post("/api/v1/feedback", json={"prediction_id": pid, "actual_fare": 50.3}).json()
    assert body["fare_error"] == pytest.approx(2.0) and body["feedback_count"] == 1
    assert (
        client.post(
            "/api/v1/feedback", json={"prediction_id": "0" * 32, "actual_fare": 10}
        ).status_code
        == 404
    )
    assert (
        client.post("/api/v1/feedback", json={"prediction_id": pid, "actual_fare": 900}).status_code
        == 422
    )


def test_b08_admin_endpoints_need_key(client):
    assert client.post("/api/v1/pipeline/jobs", json={"job_type": "retrain"}).status_code == 401
    assert (
        client.post(
            "/api/v1/pipeline/jobs", json={"job_type": "retrain"}, headers={"X-API-Key": "wrong"}
        ).status_code
        == 401
    )
    assert client.post("/api/v1/model/rollback").status_code == 401
    assert (
        client.post(
            "/api/v1/pipeline/jobs",
            json={"job_type": "retrain"},
            headers={"Authorization": f"Bearer {API_KEY}"},
        ).status_code
        == 201
    )


def test_b09_job_queue_lifecycle(client):
    """Queue -> duplicate refused -> worker claims -> worker completes."""
    job = client.post(
        "/api/v1/pipeline/jobs",
        json={"job_type": "ingest_month", "month": "2025-01"},
        headers=ADMIN,
    )
    assert job.status_code == 201
    dup = client.post(
        "/api/v1/pipeline/jobs",
        json={"job_type": "ingest_month", "month": "2025-01"},
        headers=ADMIN,
    )
    assert dup.status_code == 409
    claimed = client.post("/api/v1/pipeline/jobs/claim", headers=ADMIN).json()
    assert claimed["id"] == job.json()["id"] and claimed["status"] == "running"
    assert client.post("/api/v1/pipeline/jobs/claim", headers=ADMIN).status_code == 204
    done = client.post(
        f"/api/v1/pipeline/jobs/{claimed['id']}/complete",
        headers=ADMIN,
        json={"status": "succeeded", "message": "ok"},
    ).json()
    assert done["status"] == "succeeded"
    assert (
        client.post(
            "/api/v1/pipeline/jobs", json={"job_type": "ingest_month"}, headers=ADMIN
        ).status_code
        == 422
    )


def test_b10_drift_alert_queues_one_retrain(client):
    """A firing DataDriftDetected alert creates one retrain job; repeats of it do not."""
    alert = {
        "status": "firing",
        "alerts": [
            {
                "status": "firing",
                "labels": {"alertname": "DataDriftDetected"},
                "startsAt": "2026-11-23T06:00:00Z",
            }
        ],
    }
    first = client.post("/api/v1/alerts", json=alert, headers=ADMIN).json()
    again = client.post("/api/v1/alerts", json=alert, headers=ADMIN).json()
    other = client.post(
        "/api/v1/alerts",
        headers=ADMIN,
        json={
            "status": "firing",
            "alerts": [{"status": "firing", "labels": {"alertname": "HighCPU"}}],
        },
    ).json()
    assert (
        len(first["jobs_created"]) == 1
        and again["jobs_created"] == []
        and other["jobs_created"] == []
    )
    jobs = client.get("/api/v1/pipeline/jobs").json()
    assert jobs[0]["job_type"] == "retrain" and jobs[0]["source"] == "alert:DataDriftDetected"


def test_b11_rollback_swaps_versions(client):
    body = client.post("/api/v1/model/rollback", headers=ADMIN).json()
    assert body == {"status": "rolled_back", "champion": "2", "previous": "3"}


def test_b12_pipeline_status_and_dag(client):
    body = client.get("/api/v1/pipeline/status").json()
    assert {"from": "validate", "to": "featurize"} in body["dag"]["edges"]
    nodes = {n["id"]: n for n in body["dag"]["nodes"]}
    assert nodes["validate"]["status"] == "success" and nodes["featurize"]["status"] == "never_run"
    assert body["drift"]["drift_detected"] is True and body["window"]["incoming_month"] == "2024-01"


def test_b13_metrics_exposed_for_prometheus(client):
    """Counters, histograms, Summaries (_sum/_count) and refreshed pipeline gauges."""
    from prometheus_client import REGISTRY, generate_latest

    client.post("/api/v1/predict", json=TRIP, headers={"X-Client-Id": "session-42"})
    client.post("/api/v1/predict", json=TRIP)  # no session ID: counted by source IP
    client.app.state.refresher.refresh_once()
    text = generate_latest(REGISTRY).decode()
    for name in (
        "farecast_http_requests_total",
        "farecast_predicted_fare_dollars_bucket",
        'farecast_api_calls_total{client="session-42",endpoint="/api/v1/predict"}',
        'farecast_api_calls_total{client="testclient",endpoint="/api/v1/predict"}',
        'farecast_request_input_bytes_count{endpoint="/api/v1/predict"}',
        "farecast_predict_runtime_seconds_sum",
        "farecast_predict_runtime_seconds_count",
        'farecast_drift_psi{feature="pickup_hour"} 0.31',
        "farecast_drift_detected 1.0",
        'farecast_pipeline_stage_throughput_rows_per_second{stage="validate"} 100.0',
        'farecast_model_test_mae{target="fare"} 3.1',
        'farecast_pipeline_jobs{status="queued"} 0.0',
        'farecast_out_of_scope_share{month="2024-01"} 0.0473',
        'farecast_out_of_scope_share{month="2025-03"} 0.2211',
    ):
        assert name in text, name
    assert client.get("/metrics").status_code == 404  # metrics live on their own port now


def test_b14_model_client_maps_failures(monkeypatch):
    """Timeouts become 503 'unavailable'; model 4xx becomes 422; malformed replies become 502."""
    from farecast_api.errors import InvalidInputError, ModelServerError

    class Resp:
        def __init__(self, code, payload=None, text="err"):
            self.status_code, self._payload, self.text = code, payload, text

        def json(self):
            if self._payload is None:
                raise ValueError
            return self._payload

    session = requests.Session()
    client = ModelClient("http://model", session=session)
    monkeypatch.setattr(
        session, "post", lambda *a, **k: (_ for _ in ()).throw(requests.Timeout("slow"))
    )
    with pytest.raises(ModelUnavailableError):
        client.predict([{}])
    monkeypatch.setattr(session, "post", lambda *a, **k: Resp(400))
    with pytest.raises(InvalidInputError):
        client.predict([{}])
    monkeypatch.setattr(session, "post", lambda *a, **k: Resp(200, {"unexpected": 1}))
    with pytest.raises(ModelServerError):
        client.predict([{}])


def test_b15_version_comes_from_the_answering_run(client):
    """The served model_run_id decides the reported version, not the (possibly moved) alias."""
    client.app.state.registry.champion = {"version": "9", "run_id": "r9", "tags": []}
    body = client.post("/api/v1/predict", json=TRIP).json()
    assert body["model_run_id"] == "r3" and body["model_version"] == "3"


def test_b16_registry_run_lookup_is_cached(monkeypatch):
    """version_for_run asks MLflow once per run (search by run_id) and caches the answer."""
    from farecast_api.services import registry_client
    from farecast_api.services.registry_client import RegistryClient

    calls = []

    class Resp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"model_versions": [{"name": "farecast", "version": "4", "run_id": "abc"}]}

    def fake_get(url, params=None, timeout=None):
        calls.append((url, params))
        return Resp()

    monkeypatch.setattr(registry_client.requests, "get", fake_get)
    reg = RegistryClient("http://mlflow:5000", "farecast", "champion", "previous")
    assert reg.version_for_run("abc") == "4" and reg.version_for_run("abc") == "4"
    assert len(calls) == 1 and calls[0][1] == {"filter": "run_id='abc'"}
    assert calls[0][0].endswith("/model-versions/search")
    assert reg.version_for_run(None) is None


def test_b17_metrics_server_on_separate_port(project, tmp_path):
    """With METRICS_PORT set, /metrics is served by start_http_server on that port."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings = Settings(
        project_dir=project, data_dir=tmp_path / "db2", api_key=API_KEY, metrics_port=port
    )
    app = create_app(settings)
    app.state.model_client, app.state.registry = FakeModel(), FakeRegistry()
    with TestClient(app):
        text = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=5).text
    assert "farecast_drift_detected 1.0" in text and "farecast_api_calls_total" in text


def test_b18_stale_gauge_labels_are_removed(client, project):
    """A feature that leaves the drift report also leaves the metrics."""
    from prometheus_client import REGISTRY, generate_latest

    client.app.state.refresher.refresh_once()
    (project / "reports" / "drift.json").write_text(
        json.dumps({"drift_detected": False, "feature_psi": {"pickup_dow": 0.01}})
    )
    client.app.state.refresher.refresh_once()
    text = generate_latest(REGISTRY).decode()
    assert 'farecast_drift_psi{feature="pickup_dow"} 0.01' in text
    assert 'feature="pickup_hour"' not in text and "farecast_drift_detected 0.0" in text


def test_b19_data_docs_served_when_built(client, project):
    """/data-docs serves the Great Expectations site; before validate has run it is a 404."""
    assert client.get("/data-docs/").status_code == 404
    docs = project / "reports" / "data_docs"
    docs.mkdir()
    (docs / "index.html").write_text("<html><title>Data Docs</title></html>")
    resp = client.get("/data-docs/")
    assert resp.status_code == 200 and "Data Docs" in resp.text
    assert client.get("/").json()["data_docs"] == "/data-docs/"


def test_b20_importing_the_app_creates_no_files(tmp_path):
    """`import farecast_api.main` (which builds the module-level app) writes nothing to the cwd."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    backend = Path(__file__).resolve().parents[2] / "backend"
    env = {**os.environ, "PYTHONPATH": str(backend), "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("BACKEND_DATA_DIR", None)
    subprocess.run(
        [sys.executable, "-c", "import farecast_api.main"], cwd=tmp_path, env=env, check=True
    )
    assert list(tmp_path.iterdir()) == []
