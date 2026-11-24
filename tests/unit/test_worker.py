"""Unit tests: the retraining worker runs every job as a DVC experiment (dvc exp run -S)."""

from __future__ import annotations

import subprocess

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


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True)


@pytest.fixture
def git_project(tmp_path, monkeypatch):
    """A real git repository with committed params.yaml and dvc.lock; DVC commands faked."""
    (tmp_path / "params.yaml").write_text(PARAMS)
    (tmp_path / "dvc.lock").write_text("schema: '2.0'\n")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "feature_summary.json").write_text("{}\n")
    git(tmp_path, "init", "-q", "-b", "main")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-qm", "init")
    commands, commits = [], []
    monkeypatch.setattr(worker, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(worker, "PARAMS_PATH", tmp_path / "params.yaml")
    monkeypatch.setattr(worker, "git_commit", lambda message, env: commits.append(message))
    monkeypatch.setattr(
        worker, "run_command", lambda cmd, env: (commands.append(cmd), (0, "ok"))[1]
    )
    return tmp_path, commands, commits


def test_w04_run_pipeline_and_git(git_project):
    """run_pipeline has no -S; with git the worker commits params.yaml + dvc.lock and pushes;
    a successful job triggers no recovery."""
    _, commands, commits = git_project
    worker.execute({"id": 5, "job_type": "run_pipeline", "payload": {}}, use_git=True)
    assert commands == [["dvc", "exp", "run", "--name", "job-5-run_pipeline"], ["dvc", "push"]]
    assert commits == ["pipeline: job 5 (run_pipeline): pipeline is up to date"]


def test_w07_detached_head_refused(git_project):
    repo, commands, _ = git_project
    git(repo, "checkout", "-q", "--detach")
    with pytest.raises(PipelineJobError, match="HEAD is detached"):
        worker.execute({"id": 9, "job_type": "run_pipeline", "payload": {}}, use_git=True)
    assert commands == []  # nothing ran


def test_w08_uncommitted_params_refused_and_kept(git_project):
    """Uncommitted edits block the job and are not thrown away."""
    repo, commands, _ = git_project
    (repo / "params.yaml").write_text(PARAMS + "# my edit\n")
    with pytest.raises(PipelineJobError, match="Uncommitted changes in params.yaml"):
        worker.execute({"id": 10, "job_type": "run_pipeline", "payload": {}}, use_git=True)
    assert commands == [] and (repo / "params.yaml").read_text().endswith("# my edit\n")


def test_w09_failed_job_restores_files_and_branch(git_project, monkeypatch):
    """A job that dies mid-experiment (files changed, HEAD detached) is cleaned up."""
    repo, commands, _ = git_project

    def dying_experiment(cmd, env):
        commands.append(cmd)
        if cmd[:3] == ["dvc", "exp", "run"]:
            (repo / "params.yaml").write_text("data: {}\n")
            (repo / "dvc.lock").write_text("half written\n")
            (repo / "reports" / "feature_summary.json").unlink()  # DVC clears outputs first
            git(repo, "checkout", "-q", "--detach")
            return 137, "Killed"
        return 0, "ok"

    monkeypatch.setattr(worker, "run_command", dying_experiment)
    with pytest.raises(PipelineJobError, match="exit code 137"):
        worker.execute(
            {"id": 11, "job_type": "ingest_month", "payload": {"month": "2025-01"}}, use_git=True
        )
    assert (repo / "params.yaml").read_text() == PARAMS
    assert (repo / "dvc.lock").read_text() == "schema: '2.0'\n"
    assert (repo / "reports" / "feature_summary.json").read_text() == "{}\n"
    assert worker.current_branch() == "main"
    assert ["dvc", "checkout", "--force"] in commands


class FakeBackend:
    """Job queue endpoints of the backend, in memory."""

    def __init__(self, jobs, down_once=False):
        self.jobs, self.down_once, self.calls = jobs, down_once, []

    def list_jobs(self, limit=200):
        if self.down_once:
            self.down_once = False
            raise worker.requests.ConnectionError("backend starting")
        self.calls.append("list")
        return self.jobs

    def finish(self, job_id, status, message, log_tail):
        self.calls.append(("finish", job_id, status, message))

    def claim_next(self):
        self.calls.append("claim")
        return None


def test_w10_orphaned_running_jobs_marked_failed():
    backend = FakeBackend(
        [
            {"id": 1, "status": "running"},
            {"id": 2, "status": "queued"},
            {"id": 3, "status": "succeeded"},
            {"id": 4, "status": "running"},
        ]
    )
    assert worker.fail_orphaned_jobs(backend) == [1, 4]
    assert backend.calls == [
        "list",
        ("finish", 1, "failed", "worker restarted"),
        ("finish", 4, "failed", "worker restarted"),
    ]


def test_w11_worker_clears_orphans_before_its_first_claim(monkeypatch):
    """At start-up (even if the backend is not up yet) orphans are cleared before claiming."""
    backend = FakeBackend([{"id": 7, "status": "running"}], down_once=True)
    monkeypatch.setattr(worker, "BackendClient", lambda api, key: backend)
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    worker.main(["--once", "--no-git"])  # first round: backend down, nothing claimed
    assert backend.calls == []
    worker.main(["--once", "--no-git"])
    assert backend.calls == ["list", ("finish", 7, "failed", "worker restarted"), "claim"]
