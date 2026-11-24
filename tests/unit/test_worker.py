"""Unit tests: the retraining worker executes jobs through params.yaml and dvc repro."""

from __future__ import annotations

import pytest

from farecast.config import load_params, require
from farecast.exceptions import PipelineJobError
from farecast.pipeline import worker

PARAMS = """\
data:
  available_months: ["2024-05", "2024-06", "2025-01"]
  train_months: ["2024-05", "2024-06"]
  incoming_month: "2024-06"
retrain:
  window_months: 2
"""


@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    params = tmp_path / "params.yaml"
    params.write_text(PARAMS)
    commands = []
    monkeypatch.setattr(worker, "PARAMS_PATH", params)
    monkeypatch.setattr(
        worker, "run_command", lambda cmd, env: (commands.append(cmd), (0, "ok"))[1]
    )
    return params, commands


def test_w01_ingest_month_job(fake_project):
    params, commands = fake_project
    message, _ = worker.execute(
        {"id": 1, "job_type": "ingest_month", "payload": {"month": "2025-01"}}, use_git=False
    )
    assert require(load_params(params), "data.incoming_month") == "2025-01"
    assert ["dvc", "repro"] in commands and "2024-06 -> 2025-01" in message


def test_w02_retrain_job_rolls_window(fake_project):
    params, commands = fake_project
    worker.execute(
        {"id": 2, "job_type": "ingest_month", "payload": {"month": "2025-01"}}, use_git=False
    )
    worker.execute({"id": 3, "job_type": "retrain", "payload": {}}, use_git=False)
    assert require(load_params(params), "data.train_months") == ["2024-06", "2025-01"]


def test_w03_failed_repro_raises(fake_project, monkeypatch):
    monkeypatch.setattr(worker, "run_command", lambda cmd, env: (1, "stage failed"))
    with pytest.raises(PipelineJobError):
        worker.execute({"id": 4, "job_type": "run_pipeline", "payload": {}}, use_git=False)
    with pytest.raises(PipelineJobError):
        worker.execute({"id": 5, "job_type": "delete_everything", "payload": {}}, use_git=False)
