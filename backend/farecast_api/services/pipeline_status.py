"""Pipeline status for the Pipeline Console, built from files the pipeline writes.

Sources (all inside the project directory, mounted read-only into the container):
    dvc.yaml                      stage definitions -> the pipeline graph (DAG)
    params.yaml                   training window, monitored month, available months
    reports/pipeline_runs.jsonl   one line per stage run (status, duration, throughput)
    reports/*.json                data quality, features, metrics, promotion, drift
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import yaml

REPORT_FILES = {
    "data_quality": "data_quality.json",
    "feature_summary": "feature_summary.json",
    "train_metrics": "train_metrics.json",
    "metrics": "metrics.json",
    "promotion": "promotion.json",
    "drift": "drift.json",
}


class PipelineStatus:
    """Reads pipeline state from disk on demand (cheap: the files are small)."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = project_dir
        self.reports_dir = project_dir / "reports"

    def _read_yaml(self, name: str) -> dict[str, Any]:
        path = self.project_dir / name
        if not path.exists():
            return {}
        with open(path) as f:
            return yaml.safe_load(f) or {}

    def report(self, key: str) -> dict[str, Any] | None:
        path = self.reports_dir / REPORT_FILES[key]
        if not path.exists():
            return None
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """The most recent stage runs, newest first."""
        path = self.reports_dir / "pipeline_runs.jsonl"
        if not path.exists():
            return []
        with open(path) as f:
            tail = deque(f, maxlen=limit)
        records = []
        for line in tail:
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
        return list(reversed(records))

    def last_run_per_stage(self) -> dict[str, dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for record in self.runs(limit=500):
            latest.setdefault(record["stage"], record)
        return latest

    def dag(self) -> dict[str, Any]:
        """Stages as nodes and data dependencies as edges, parsed from dvc.yaml.

        Stage B depends on stage A when one of B's ``deps`` is (inside) one of A's ``outs``.
        """
        stages = self._read_yaml("dvc.yaml").get("stages", {})
        outs: dict[str, list[str]] = {}
        for name, stage in stages.items():
            paths = []
            for key in ("outs", "metrics", "plots"):
                for item in stage.get(key, []) or []:
                    paths.append(next(iter(item)) if isinstance(item, dict) else item)
            outs[name] = paths

        latest = self.last_run_per_stage()
        nodes, edges = [], []
        for name, stage in stages.items():
            last = latest.get(name, {})
            nodes.append(
                {
                    "id": name,
                    "cmd": stage.get("cmd"),
                    "status": last.get("status", "never_run"),
                    "last_run_at": last.get("ended_at"),
                    "duration_s": last.get("duration_s"),
                    "rows_in": last.get("rows_in"),
                    "throughput_rows_per_s": last.get("throughput_rows_per_s"),
                    "error": last.get("error"),
                }
            )
            for dep in stage.get("deps", []) or []:
                for upstream, paths in outs.items():
                    if upstream != name and any(
                        dep == p or dep.startswith(p.rstrip("/") + "/") for p in paths
                    ):
                        edges.append({"from": upstream, "to": name})
        unique_edges = [dict(t) for t in {tuple(e.items()) for e in edges}]
        return {"nodes": nodes, "edges": sorted(unique_edges, key=lambda e: (e["from"], e["to"]))}

    def data_window(self) -> dict[str, Any]:
        data = self._read_yaml("params.yaml").get("data", {})
        return {
            "train_months": data.get("train_months", []),
            "incoming_month": data.get("incoming_month"),
            "available_months": data.get("available_months", []),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "dag": self.dag(),
            "window": self.data_window(),
            **{key: self.report(key) for key in REPORT_FILES},
        }
