"""Retraining worker: runs pipeline jobs that the backend has queued.

Why a separate worker? The backend container must stay small and fast, while the
pipeline needs Java, Spark, the full dataset and the git repository. So the backend only
*queues* jobs (from the Pipeline Console or from a Prometheus drift alert), and this
worker, running next to the repository, *executes* them.

Job types:
    run_pipeline   run ``dvc repro`` (re-runs only stages whose inputs changed)
    ingest_month   make a new month the monitored month, then ``dvc repro``
    retrain        roll the training window forward to include the newest data, then ``dvc repro``

After a successful job the worker commits params.yaml and dvc.lock, so every automated
retrain is reproducible from a git commit, and pushes data to the DVC remote.

Run it with:  python -m farecast.pipeline.worker      (or: make worker)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from typing import Any

import requests

from farecast.config import PARAMS_PATH, PROJECT_ROOT
from farecast.exceptions import PipelineJobError
from farecast.logging_utils import get_logger
from farecast.pipeline.params_editor import roll_train_window, set_incoming_month

logger = get_logger("farecast.worker")
LOG_TAIL_LINES = 60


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

    def finish(self, job_id: int, status: str, message: str, log_tail: str) -> None:
        resp = requests.post(
            f"{self.base_url}/api/v1/pipeline/jobs/{job_id}/complete",
            headers=self.headers,
            json={"status": status, "message": message[:500], "log_tail": log_tail[-8000:]},
            timeout=10,
        )
        resp.raise_for_status()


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


def execute(job: dict[str, Any], use_git: bool) -> tuple[str, str]:
    """Run one job; return (summary message, log tail). Raises PipelineJobError on failure."""
    job_type, payload = job["job_type"], job.get("payload") or {}
    env = {**os.environ, "FARECAST_PIPELINE_RUN_ID": f"job-{job['id']}"}
    message = ""

    if job_type == "ingest_month":
        change = set_incoming_month(PARAMS_PATH, payload["month"])
        message = (
            f"incoming month {change['previous_incoming_month']} -> {change['incoming_month']}"
        )
        if use_git:
            git_commit(f"pipeline: monitor month {payload['month']} (job {job['id']})", env)
    elif job_type == "retrain":
        change = roll_train_window(PARAMS_PATH)
        message = f"train window -> {change['train_months'][0]}..{change['train_months'][-1]}"
        if not change["changed"]:
            message = "train window already includes the newest data; re-running pipeline"
        if use_git and change["changed"]:
            git_commit(f"retrain: window {','.join(change['train_months'])} (job {job['id']})", env)
    elif job_type != "run_pipeline":
        raise PipelineJobError(f"Unknown job type '{job_type}'")

    code, tail = run_command(["dvc", "repro"], env)
    if code != 0:
        raise PipelineJobError(f"dvc repro failed with exit code {code}", tail)
    if use_git:
        git_commit(f"pipeline: dvc.lock after job {job['id']} ({job_type})", env)
        run_command(["dvc", "push"], env)
    return (message or "pipeline is up to date") + "; dvc repro succeeded", tail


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
    while True:
        try:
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
