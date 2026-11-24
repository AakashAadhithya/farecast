"""SQLite storage for predictions, user feedback and the pipeline job queue.

SQLite is enough here: one backend process, small rows, and the file lives on a Docker
volume so it survives container restarts. A lock serialises writes from request threads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    request_json TEXT NOT NULL,
    fare_estimate REAL NOT NULL,
    duration_estimate REAL NOT NULL,
    model_version TEXT
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL REFERENCES predictions(id),
    created_at TEXT NOT NULL,
    actual_fare REAL NOT NULL,
    actual_duration REAL,
    fare_abs_error REAL NOT NULL,
    duration_abs_error REAL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    source TEXT NOT NULL,
    dedupe_key TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    message TEXT,
    log_tail TEXT
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""

JOB_COLUMNS = "id, job_type, payload_json, status, source, created_at, started_at, finished_at, message, log_tail"


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    """Thread-safe access to the backend database."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._db: sqlite3.Connection | None = None

    @property
    def _conn(self) -> sqlite3.Connection:
        """Open (and create) the database on first use, so importing the app writes nothing."""
        if self._db is None:
            with self._init_lock:
                if self._db is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    conn = sqlite3.connect(self.path, check_same_thread=False)
                    conn.row_factory = sqlite3.Row
                    conn.executescript(SCHEMA)
                    conn.commit()
                    self._db = conn
        return self._db

    # ---- predictions and feedback -------------------------------------------------
    def save_prediction(
        self, pid: str, request: dict, fare: float, duration: float, version: str | None
    ):
        with self._lock:
            self._conn.execute(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
                (pid, utc_now(), json.dumps(request, default=str), fare, duration, version),
            )
            self._conn.commit()

    def get_prediction(self, pid: str) -> dict[str, Any] | None:
        row = self._conn.execute("SELECT * FROM predictions WHERE id = ?", (pid,)).fetchone()
        return dict(row) if row else None

    def save_feedback(
        self,
        pid: str,
        actual_fare: float,
        actual_duration: float | None,
        fare_err: float,
        duration_err: float | None,
    ) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO feedback (prediction_id, created_at, actual_fare, actual_duration,"
                " fare_abs_error, duration_abs_error) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, utc_now(), actual_fare, actual_duration, fare_err, duration_err),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def live_mae(self, window: int) -> dict[str, Any]:
        """Mean absolute error over the most recent ``window`` feedback records."""
        row = self._conn.execute(
            "SELECT AVG(fare_abs_error) AS fare_mae, AVG(duration_abs_error) AS duration_mae, COUNT(*) AS n"
            " FROM (SELECT * FROM feedback ORDER BY id DESC LIMIT ?)",
            (window,),
        ).fetchone()
        return {"fare_mae": row["fare_mae"], "duration_mae": row["duration_mae"], "count": row["n"]}

    def counts(self) -> dict[str, int]:
        preds = self._conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        fb = self._conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        return {"predictions": preds, "feedback": fb}

    # ---- job queue -------------------------------------------------------------
    @staticmethod
    def _job(row: sqlite3.Row) -> dict[str, Any]:
        job = dict(row)
        job["payload"] = json.loads(job.pop("payload_json") or "{}")
        return job

    def create_job(self, job_type: str, payload: dict, source: str, dedupe_key: str | None = None):
        """Queue a job unless an identical one is already queued/running or was deduplicated.

        Returns (job, created) where created is False if an existing job was returned.
        """
        with self._lock:
            if dedupe_key:
                row = self._conn.execute(
                    f"SELECT {JOB_COLUMNS} FROM jobs WHERE dedupe_key = ?", (dedupe_key,)
                ).fetchone()
                if row:
                    return self._job(row), False
            row = self._conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE job_type = ? AND payload_json = ?"
                " AND status IN ('queued', 'running')",
                (job_type, json.dumps(payload, sort_keys=True)),
            ).fetchone()
            if row:
                return self._job(row), False
            cur = self._conn.execute(
                "INSERT INTO jobs (job_type, payload_json, status, source, dedupe_key, created_at)"
                " VALUES (?, ?, 'queued', ?, ?, ?)",
                (job_type, json.dumps(payload, sort_keys=True), source, dedupe_key, utc_now()),
            )
            self._conn.commit()
            job_id = cur.lastrowid
        return self.get_job(int(job_id)), True

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            f"SELECT {JOB_COLUMNS} FROM jobs WHERE id = ?", (job_id,)
        ).fetchone()
        return self._job(row) if row else None

    def claim_next_job(self) -> dict[str, Any] | None:
        """Atomically mark the oldest queued job as running and return it."""
        with self._lock:
            row = self._conn.execute(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE status = 'queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if not row:
                return None
            self._conn.execute(
                "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
                (utc_now(), row["id"]),
            )
            self._conn.commit()
        return self.get_job(int(row["id"]))

    def complete_job(
        self, job_id: int, status: str, message: str, log_tail: str
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                "UPDATE jobs SET status = ?, finished_at = ?, message = ?, log_tail = ? WHERE id = ?",
                (status, utc_now(), message, log_tail, job_id),
            )
            self._conn.commit()
        return self.get_job(job_id)

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            f"SELECT {JOB_COLUMNS} FROM jobs ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [self._job(r) for r in rows.fetchall()]

    def job_status_counts(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
        ).fetchall()
        return {r["status"]: r["n"] for r in rows}
