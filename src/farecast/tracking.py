"""Pipeline run tracking and reproducibility helpers.

``track_stage`` wraps every DVC stage. It appends one JSON line per stage run to
``reports/pipeline_runs.jsonl`` with status, duration, row counts and throughput.
The backend reads this file to drive the Pipeline Console and Prometheus metrics.

The git helpers record which commit produced an MLflow run, so every experiment can be
reproduced from a commit hash plus an MLflow run ID.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import traceback
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from farecast.config import REPORTS_DIR
from farecast.logging_utils import get_logger

logger = get_logger("farecast.tracking")
RUNS_FILE = REPORTS_DIR / "pipeline_runs.jsonl"


class StageRun:
    """Mutable record that a stage fills in while it runs."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.rows_in: int | None = None
        self.rows_out: int | None = None
        self.extra: dict[str, Any] = {}

    def set_rows(self, rows_in: int | None = None, rows_out: int | None = None) -> None:
        """Record how many rows the stage read and wrote."""
        if rows_in is not None:
            self.rows_in = int(rows_in)
        if rows_out is not None:
            self.rows_out = int(rows_out)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _append_record(record: dict[str, Any]) -> None:
    try:
        RUNS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(RUNS_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        logger.exception("Could not write pipeline run record for stage %s", record["stage"])


@contextmanager
def track_stage(stage: str):
    """Time a pipeline stage and log its outcome, even when it fails.

    Usage::

        with track_stage("validate") as run:
            ...
            run.set_rows(rows_in=n_in, rows_out=n_out)
    """
    run = StageRun(stage)
    pipeline_run_id = os.environ.get("FARECAST_PIPELINE_RUN_ID") or f"manual-{uuid.uuid4().hex[:8]}"
    started_at = _utc_now()
    start = time.perf_counter()
    logger.info("Stage '%s' started (pipeline run %s)", stage, pipeline_run_id)
    status, error = "success", None
    try:
        yield run
    except Exception as exc:
        status = "failed"
        # Keep only the first line: Spark errors can carry thousands of lines of Java stack.
        first_line = (str(exc).strip().splitlines() or [""])[0]
        error = f"{type(exc).__name__}: {first_line}"[:300]
        logger.error("Stage '%s' failed: %s\n%s", stage, error, traceback.format_exc())
        raise
    finally:
        duration = time.perf_counter() - start
        throughput = None
        if run.rows_in and duration > 0:
            throughput = round(run.rows_in / duration, 1)
        record = {
            "pipeline_run_id": pipeline_run_id,
            "stage": stage,
            "status": status,
            "started_at": started_at,
            "ended_at": _utc_now(),
            "duration_s": round(duration, 2),
            "rows_in": run.rows_in,
            "rows_out": run.rows_out,
            "throughput_rows_per_s": throughput,
            "error": error,
            **run.extra,
        }
        _append_record(record)
        logger.info(
            "Stage '%s' %s in %.1fs (rows in=%s, out=%s, %s rows/s)",
            stage,
            status,
            duration,
            run.rows_in,
            run.rows_out,
            throughput,
        )


def git_info() -> dict[str, str]:
    """Return the current git commit and whether the working tree has uncommitted changes."""

    def _run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()

    try:
        commit = _run("rev-parse", "HEAD")
        # Pipeline outputs change between stages, so they do not count as uncommitted code.
        dirty = bool(
            _run(
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--",
                ":(top)",
                ":(top,exclude)dvc.lock",
                ":(top,exclude)reports",
                ":(top,exclude)models",
            )
        )
        branch = _run("rev-parse", "--abbrev-ref", "HEAD")
        return {"git_commit": commit, "git_dirty": str(dirty).lower(), "git_branch": branch}
    except (subprocess.SubprocessError, FileNotFoundError):
        return {"git_commit": "unknown", "git_dirty": "unknown", "git_branch": "unknown"}


def directory_fingerprint(path: str | Path) -> str:
    """MD5 over the file names and contents under a path (a data version identifier).

    This mirrors what DVC stores in dvc.lock, but works even before dvc.lock exists.
    """
    p = Path(path)
    digest = hashlib.md5()
    files = sorted(f for f in p.rglob("*") if f.is_file()) if p.is_dir() else [p]
    for f in files:
        digest.update(str(f.relative_to(p.parent)).encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()
