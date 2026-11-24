"""Unit tests: the model server's post-deployment smoke test and automatic rollback."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import serve

RUNS = {"4": "run-four", "5": "run-five"}


class FakeRegistry:
    def __init__(self):
        self.aliases = {}

    def get_model_version(self, name, version):
        return SimpleNamespace(run_id=RUNS[str(version)])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)


class FakeResponse:
    def __init__(self, status=200, answer=None):
        self.status_code, self._answer, self.text = status, answer, "body"

    def json(self):
        return {"predictions": [self._answer]}


@pytest.fixture
def supervisor(monkeypatch):
    # A real MlflowClient would create a local mlflow.db in the working directory.
    monkeypatch.setattr(serve, "MlflowClient", FakeRegistry)
    sup = serve.Supervisor()
    started = []

    def fake_start(version):
        started.append(version)
        sup.version, sup.proc = version, object()

    def fake_stop():
        sup.proc = None

    monkeypatch.setattr(sup, "start", fake_start)
    monkeypatch.setattr(sup, "stop", fake_stop)
    sup.started = started
    return sup


def answer(run_id, fare=52.0):
    return {"fare_estimate": fare, "model_run_id": run_id}


def test_m01_smoke_test_passes(supervisor, monkeypatch):
    monkeypatch.setattr(
        serve.requests, "post", lambda *a, **k: FakeResponse(200, answer("run-five"))
    )
    supervisor.start("5")
    passed, detail = supervisor.smoke_test("5")
    assert passed and "run-five" in detail


@pytest.mark.parametrize(
    "response, reason",
    [
        (FakeResponse(200, answer("run-four")), "is not v5's run"),  # old process still answers
        (FakeResponse(200, answer("run-five", fare=900.0)), "outside"),
        (FakeResponse(500, None), "HTTP 500"),
        (FakeResponse(200, {"model_run_id": "run-five"}), "malformed"),
    ],
)
def test_m02_smoke_test_failures(supervisor, monkeypatch, response, reason):
    monkeypatch.setattr(serve.requests, "post", lambda *a, **k: response)
    supervisor.start("5")
    passed, detail = supervisor.smoke_test("5")
    assert not passed and reason in detail


def test_m03_slow_answer_fails(supervisor, monkeypatch):
    monkeypatch.setattr(serve, "SMOKE_MAX_LATENCY_S", 0.0)
    monkeypatch.setattr(
        serve.requests, "post", lambda *a, **k: FakeResponse(200, answer("run-five"))
    )
    supervisor.start("5")
    passed, detail = supervisor.smoke_test("5")
    assert not passed and "latency" in detail


def test_m04_failed_smoke_test_rolls_back(supervisor, monkeypatch):
    """v5 answers with the wrong run: @champion goes back to v4, v4 restarts, counter +1."""
    monkeypatch.setattr(
        serve.requests, "post", lambda *a, **k: FakeResponse(200, answer("run-four"))
    )
    supervisor.start("4")
    before = serve.ROLLBACKS._value.get()
    supervisor.deploy("5")
    assert supervisor.client.aliases == {serve.MODEL_ALIAS: "4"}
    assert supervisor.started == ["4", "5", "4"] and supervisor.version == "4"
    assert serve.ROLLBACKS._value.get() == before + 1


def test_m05_passing_deploy_and_first_start_never_roll_back(supervisor, monkeypatch):
    monkeypatch.setattr(serve.requests, "post", lambda *a, **k: FakeResponse(500, None))
    supervisor.deploy("5")  # first start: nothing to roll back to
    assert supervisor.client.aliases == {} and supervisor.version == "5"
    monkeypatch.setattr(
        serve.requests, "post", lambda *a, **k: FakeResponse(200, answer("run-four"))
    )
    supervisor.deploy("4")
    assert supervisor.client.aliases == {} and supervisor.version == "4"
