"""Retraining worker: runs pipeline jobs that the backend has queued.

Why a separate worker? The backend container must stay small and fast, while the
pipeline needs Java, Spark, the full dataset and the git repository. So the backend only
*queues* jobs (from the Pipeline Console or from a Prometheus drift alert), and this
worker, running next to the repository, *executes* them.

Every job is a DVC experiment (DA3408 Lecture 11):
``dvc exp run --name job-<id>-<type> -S key=<json value>``. DVC writes the new parameter
values into params.yaml (keeping its comments), re-runs only the stages they affect and
records the experiment.

Job types:
    run_pipeline   no parameter change (re-runs only stages whose inputs changed)
    ingest_month   -S data.incoming_month (and data.available_months if the month is new)
    retrain        -S data.train_months: the newest ``retrain.window_months`` months up to the
                   incoming month

After a successful job the worker commits params.yaml and dvc.lock, so every automated
retrain is reproducible from a git commit, and pushes data to the DVC remote.

Orphaned jobs: at start-up the worker marks any job still "running" (left by a worker that
crashed) as failed with "worker restarted", so it no longer blocks new or alert-triggered
jobs as a duplicate. FareCast runs a single worker.

Git safety (when committing): a job is refused before it starts if HEAD is detached (for
example after an interrupted experiment) or if params.yaml or dvc.lock have uncommitted
changes. If a job fails after starting, params.yaml and dvc.lock are restored from HEAD, the
branch the job started from is checked out again, git-tracked reports the failed run deleted
are restored and DVC outputs are restored to match dvc.lock.

Run it with:  python -m farecast.pipeline.worker      (or: make worker)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from typing import Any

import requests

from farecast.config import PARAMS_PATH, PROJECT_ROOT, load_params, require
from farecast.exceptions import ConfigError, PipelineJobError
from farecast.logging_utils import get_logger

logger = get_logger("farecast.worker")
LOG_TAIL_LINES = 60
MONTH_PATTERN = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def validate_month(month: Any) -> str:
    """Raise ConfigError unless ``month`` looks like YYYY-MM."""
    if not isinstance(month, str) or not MONTH_PATTERN.match(month):
        raise ConfigError(f"Invalid month '{month}', expected YYYY-MM")
    return month


def next_train_window(params: dict[str, Any]) -> list[str]:
    """The newest ``retrain.window_months`` available months up to the incoming month.

    Example: available = 2024-01..2024-06 and 2025-01..03, incoming = 2025-01, window = 6
    gives 2024-02..2024-06 + 2025-01.
    """
    window = int(require(params, "retrain.window_months"))
    incoming = validate_month(str(require(params, "data.incoming_month")))
    eligible = sorted(
        str(m) for m in require(params, "data.available_months") if str(m) <= incoming
    )
    return eligible[-window:]


def experiment_command(name: str, changes: dict[str, Any]) -> list[str]:
    """``dvc exp run --name <name> -S key=<json value> ...``"""
    cmd = ["dvc", "exp", "run", "--name", name]
    for key, value in changes.items():
        cmd += ["-S", f"{key}={json.dumps(value)}"]
    return cmd


class BackendClient:
    """Minimal REST client for the backend's job queue endpoints."""

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-API-Key": api_key}

    def claim_next(self) -> dict[str, Any] | None:
        resp = requests.post(
            f"{self.base_url}/api/v1/pipeline/jobs/claim", headers=self.headers, timeout=10
        )
        if resp.status_code == 204:
            return None
        resp.raise_for_status()
        return resp.json()

    def list_jobs(self, limit: int = 200) -> list[dict[str, Any]]:
        resp = requests.get(
            f"{self.base_url}/api/v1/pipeline/jobs",
            params={"limit": limit},
            headers=self.headers,
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()

    def finish(self, job_id: int, status: str, message: str, log_tail: str) -> None:
        resp = requests.post(
            f"{self.base_url}/api/v1/pipeline/jobs/{job_id}/complete",
            headers=self.headers,
            json={"status": status, "message": message[:500], "log_tail": log_tail[-8000:]},
            timeout=10,
        )
        resp.raise_for_status()


def fail_orphaned_jobs(client: BackendClient) -> list[int]:
    """Mark jobs left "running" by a previous worker as failed ("worker restarted").

    A worker that crashed or was killed mid-job never reports back, so its job would stay
    "running" for ever and block identical jobs (including alert-triggered retrains) as
    duplicates. FareCast runs one worker, so at start-up nothing can legitimately be running.
    """
    orphans = [j["id"] for j in client.list_jobs() if j.get("status") == "running"]
    for job_id in orphans:
        client.finish(job_id, "failed", "worker restarted", "")
        logger.warning("Job %s was still running from a previous worker; marked failed", job_id)
    return orphans


def run_command(cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Run a command in the project root, streaming output; return (exit code, last lines)."""
    logger.info("$ %s", " ".join(cmd))
    proc = subprocess.Popen(
        cmd, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
        lines = lines[-LOG_TAIL_LINES:]
    return proc.wait(), "".join(lines)


TRACKED = ["params.yaml", "dvc.lock"]


def git(*args: str) -> subprocess.CompletedProcess:
    """Run a git command in the project root (never raises)."""
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True)


def current_branch() -> str | None:
    """The checked-out branch, or None when HEAD is detached."""
    result = git("symbolic-ref", "--quiet", "--short", "HEAD")
    return result.stdout.strip() if result.returncode == 0 else None


def preflight() -> str | None:
    """Refuse to start a job on a detached HEAD or with uncommitted params.yaml / dvc.lock.

    Returns the branch the job starts from (None outside a git repository).
    """
    if git("rev-parse", "--git-dir").returncode:
        return None
    branch = current_branch()
    if branch is None:
        raise PipelineJobError(
            "HEAD is detached (an earlier experiment may have been interrupted). "
            "Check out the project branch (git checkout <branch>) before running jobs."
        )
    dirty = git("status", "--porcelain", "--", *TRACKED).stdout.rstrip()  # "XY path" lines
    if dirty:
        changed = ", ".join(line[3:] for line in dirty.splitlines())
        raise PipelineJobError(
            f"Uncommitted changes in {changed}. Commit or restore them before running jobs."
        )
    return branch


def recover(branch: str | None, env: dict[str, str]) -> None:
    """After a failed job: params.yaml and dvc.lock from HEAD, back on ``branch``, DVC
    outputs matching dvc.lock again (best effort; every step is logged)."""
    if git("rev-parse", "--git-dir").returncode:
        return
    present = [f for f in TRACKED if git("cat-file", "-e", f"HEAD:{f}").returncode == 0]
    if present:
        git("checkout", "HEAD", "--", *present)
    # DVC deletes a stage's outputs when the stage starts; bring back git-tracked reports it
    # deleted (files it rewrote are left alone: they may be valid results of earlier stages).
    deleted = git("ls-files", "--deleted", "--", "reports", "models").stdout.split()
    if deleted:
        git("checkout", "HEAD", "--", *deleted)
        present += deleted
    if branch and current_branch() != branch:
        result = git("checkout", branch)
        if result.returncode:
            logger.error("Could not check out %s again: %s", branch, result.stderr.strip())
        else:
            logger.warning("Checked out %s again after the failed job", branch)
    code, _ = run_command(["dvc", "checkout", "--force"], env)
    logger.warning(
        "Restored %s from HEAD after the failed job%s",
        " and ".join(present) or "nothing",
        "" if code == 0 else " (dvc checkout failed; run it by hand)",
    )


def git_commit(message: str, env: dict[str, str]) -> None:
    """Commit params.yaml and dvc.lock if they changed (no-op outside a git repository)."""
    if subprocess.run(
        ["git", "rev-parse", "--git-dir"], cwd=PROJECT_ROOT, capture_output=True
    ).returncode:
        logger.info("Not a git repository; skipping commit")
        return
    subprocess.run(
        ["git", "add", "params.yaml", "dvc.lock"], cwd=PROJECT_ROOT, env=env, check=False
    )
    staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=PROJECT_ROOT)
    if staged.returncode != 0:
        subprocess.run(["git", "commit", "-m", message], cwd=PROJECT_ROOT, env=env, check=False)
        logger.info("Committed: %s", message)


def plan(job: dict[str, Any], params: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Parameter changes (for -S) and a summary message for one job."""
    job_type, payload = job["job_type"], job.get("payload") or {}
    data = require(params, "data")
    if job_type == "ingest_month":
        month = validate_month(payload.get("month"))
        changes: dict[str, Any] = {"data.incoming_month": month}
        available = [str(m) for m in data["available_months"]]
        if month not in available:
            changes["data.available_months"] = sorted(available + [month])
        return changes, f"incoming month {data['incoming_month']} -> {month}"
    if job_type == "retrain":
        window = next_train_window(params)
        if window == [str(m) for m in data["train_months"]]:
            return {}, "train window already includes the newest data; re-running pipeline"
        return {"data.train_months": window}, f"train window -> {window[0]}..{window[-1]}"
    if job_type == "run_pipeline":
        return {}, "pipeline is up to date"
    raise PipelineJobError(f"Unknown job type '{job_type}'")


def execute(job: dict[str, Any], use_git: bool) -> tuple[str, str]:
    """Run one job as a DVC experiment; return (summary, log tail). Raises PipelineJobError."""
    env = {**os.environ, "FARECAST_PIPELINE_RUN_ID": f"job-{job['id']}"}
    branch = preflight() if use_git else None  # refuses before anything is changed
    try:
        try:
            changes, message = plan(job, load_params(PARAMS_PATH))
        except ConfigError as exc:
            raise PipelineJobError(str(exc)) from exc
        name = f"job-{job['id']}-{job['job_type']}"
        code, tail = run_command(experiment_command(name, changes), env)
        if code != 0:
            raise PipelineJobError(f"dvc exp run failed with exit code {code}", tail)
        if use_git:
            git_commit(f"pipeline: job {job['id']} ({job['job_type']}): {message}", env)
            run_command(["dvc", "push"], env)
        return f"{message}; dvc exp run {name} succeeded", tail
    except Exception:
        if use_git:
            recover(branch, env)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FareCast retraining worker")
    parser.add_argument(
        "--api", default=os.environ.get("FARECAST_API_URL", "http://localhost:8000")
    )
    parser.add_argument("--api-key", default=os.environ.get("FARECAST_API_KEY", "change-me"))
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--once", action="store_true", help="process at most one job and exit")
    parser.add_argument(
        "--no-git", action="store_true", help="do not commit or dvc push after jobs"
    )
    args = parser.parse_args(argv)

    client = BackendClient(args.api, args.api_key)
    logger.info("Worker polling %s every %.0fs", args.api, args.poll_seconds)
    orphans_checked = False
    while True:
        try:
            if not orphans_checked:  # before the first claim, once the backend answers
                fail_orphaned_jobs(client)
                orphans_checked = True
            job = client.claim_next()
        except requests.RequestException as exc:
            logger.warning("Backend not reachable (%s); retrying", exc)
            job = None
        if job:
            logger.info("Running job %s (%s) %s", job["id"], job["job_type"], job.get("payload"))
            try:
                message, tail = execute(job, use_git=not args.no_git)
                client.finish(job["id"], "succeeded", message, tail)
                logger.info("Job %s succeeded: %s", job["id"], message)
            except Exception as exc:
                tail = (
                    exc.args[1] if isinstance(exc, PipelineJobError) and len(exc.args) > 1 else ""
                )
                logger.exception("Job %s failed", job["id"])
                try:
                    client.finish(job["id"], "failed", str(exc.args[0] if exc.args else exc), tail)
                except requests.RequestException:
                    logger.error("Could not report failure of job %s", job["id"])
        if args.once:
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
