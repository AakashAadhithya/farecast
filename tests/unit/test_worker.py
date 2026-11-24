"""Unit tests: the retraining worker runs every job as a DVC experiment (dvc exp run -S)."""

from __future__ import annotations

import pytest

from farecast.exceptions import ConfigError, PipelineJobError
from farecast.pipeline import worker

PARAMS = """\
data:
  # months on disk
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
    commands, commits = [], []
    monkeypatch.setattr(worker, "PARAMS_PATH", params)
    monkeypatch.setattr(
        worker, "run_command", lambda cmd, env: (commands.append(cmd), (0, "ok"))[1]
    )
    monkeypatch.setattr(worker, "git_commit", lambda message, env: commits.append(message))
    return params, commands, commits


def test_w01_ingest_month_is_an_experiment(fake_project):
    params, commands, _ = fake_project
    message, _ = worker.execute(
        {"id": 1, "job_type": "ingest_month", "payload": {"month": "2025-01"}}, use_git=False
    )
    assert commands == [
        ["dvc", "exp", "run", "--name", "job-1-ingest_month", "-S", 'data.incoming_month="2025-01"']
    ]
    assert "2024-06 -> 2025-01" in message and "job-1-ingest_month" in message
    assert params.read_text() == PARAMS  # DVC edits params.yaml, the worker does not


def test_w02_new_month_is_added_to_available_months(fake_project):
    _, commands, _ = fake_project
    worker.execute(
        {"id": 2, "job_type": "ingest_month", "payload": {"month": "2025-02"}}, use_git=False
    )
    assert commands[0][-2:] == [
        "-S",
        'data.available_months=["2024-05", "2024-06", "2025-01", "2025-02"]',
    ]


def test_w03_retrain_rolls_the_window(fake_project):
    params, commands, _ = fake_project
    params.write_text(PARAMS.replace('incoming_month: "2024-06"', 'incoming_month: "2025-01"'))
    message, _ = worker.execute({"id": 3, "job_type": "retrain", "payload": {}}, use_git=False)
    assert commands[0] == [
        "dvc",
        "exp",
        "run",
        "--name",
        "job-3-retrain",
        "-S",
        'data.train_months=["2024-06", "2025-01"]',
    ]
    assert "2024-06..2025-01" in message
    params.write_text(PARAMS)  # window already up to date: plain experiment, no -S
    worker.execute({"id": 4, "job_type": "retrain", "payload": {}}, use_git=False)
    assert commands[1] == ["dvc", "exp", "run", "--name", "job-4-retrain"]


def test_w04_run_pipeline_and_git(fake_project):
    """run_pipeline has no -S; with git the worker commits params.yaml + dvc.lock and pushes."""
    _, commands, commits = fake_project
    worker.execute({"id": 5, "job_type": "run_pipeline", "payload": {}}, use_git=True)
    assert commands == [["dvc", "exp", "run", "--name", "job-5-run_pipeline"], ["dvc", "push"]]
    assert commits == ["pipeline: job 5 (run_pipeline): pipeline is up to date"]


def test_w05_failures(fake_project, monkeypatch):
    with pytest.raises(PipelineJobError, match="Invalid month"):
        worker.execute(
            {"id": 6, "job_type": "ingest_month", "payload": {"month": "2025-13"}}, use_git=False
        )
    with pytest.raises(PipelineJobError, match="Unknown job type"):
        worker.execute({"id": 7, "job_type": "delete_everything", "payload": {}}, use_git=False)
    monkeypatch.setattr(worker, "run_command", lambda cmd, env: (1, "stage failed"))
    with pytest.raises(PipelineJobError, match="dvc exp run failed"):
        worker.execute({"id": 8, "job_type": "run_pipeline", "payload": {}}, use_git=False)


@pytest.mark.parametrize("bad", ["2025-13", "25-01", "2025/01", "", None])
def test_w06_invalid_month_rejected(bad):
    with pytest.raises(ConfigError):
        worker.validate_month(bad)
