"""Prometheus instrumentation of the backend (DA3408 Lecture 9, Assignment A4, ai_app.py).

The metrics are served by ``prometheus_client.start_http_server`` on their own port
(METRICS_PORT, 18000 by default), separate from the API, as in the course's ai_app.py.

Metric types used:
- Counters: requests by method/endpoint/status, API calls by endpoint and client (the
  Streamlit session ID from the X-Client-Id header, or else the source IP), predictions,
  feedback, model-server errors, jobs, alerts.
- Histograms: request latency, predicted fares and durations, model-server latency.
- Summaries: request payload size and predict runtime (``_sum`` / ``_count``, as in ai_app.py).
- Gauges: pipeline state read from report files and the database (drift statistics, test
  metrics, stage status/duration/throughput, live MAE from rider feedback, the job queue,
  the Flex Fare share per month),
  refreshed every 5 seconds by a background thread (``StatusRefresher``).
"""

from __future__ import annotations

import logging
import math
import threading
from typing import TYPE_CHECKING

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    Info,
    Summary,
    disable_created_metrics,
    start_http_server,
)

if TYPE_CHECKING:
    from farecast_api.services.pipeline_status import PipelineStatus
    from farecast_api.services.store import Store

disable_created_metrics()
logger = logging.getLogger("farecast_api")
REFRESH_SECONDS = 5.0

# ---- live request metrics ---------------------------------------------------------------
HTTP_REQUESTS = Counter(
    "farecast_http_requests_total", "HTTP requests handled", ["method", "endpoint", "status"]
)
HTTP_LATENCY = Histogram(
    "farecast_http_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
API_CALLS = Counter(
    "farecast_api_calls_total",
    "API calls by endpoint and client (X-Client-Id session ID, or else the source IP)",
    ["endpoint", "client"],
)
REQUEST_BYTES = Summary(
    "farecast_request_input_bytes", "Request payload size in bytes (POST requests)", ["endpoint"]
)
PREDICT_RUNTIME = Summary(
    "farecast_predict_runtime_seconds", "Time spent answering /api/v1/predict"
)
PREDICTIONS = Counter("farecast_predictions_total", "Successful predictions", ["model_version"])
PREDICTED_FARE = Histogram(
    "farecast_predicted_fare_dollars",
    "Predicted fare",
    buckets=(5, 10, 15, 20, 30, 40, 60, 80, 120),
)
PREDICTED_DURATION = Histogram(
    "farecast_predicted_duration_minutes",
    "Predicted trip duration",
    buckets=(5, 10, 15, 20, 30, 45, 60, 90),
)
MODEL_SERVER_LATENCY = Histogram(
    "farecast_model_server_latency_seconds",
    "Latency of calls to the model server",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2),
)
MODEL_SERVER_ERRORS = Counter(
    "farecast_model_server_errors_total", "Failed model server calls", ["reason"]
)
FEEDBACK = Counter("farecast_feedback_total", "Actual fares reported by users")
JOBS_CREATED = Counter(
    "farecast_jobs_created_total", "Pipeline jobs queued", ["job_type", "source"]
)
ALERTS_RECEIVED = Counter(
    "farecast_alerts_received_total", "Alerts received from Alertmanager", ["alertname"]
)
BUILD_INFO = Info("farecast_backend_build", "Backend build information")

# ---- pipeline state gauges (refreshed by StatusRefresher) -------------------------------
DRIFT_DETECTED = Gauge("farecast_drift_detected", "1 if the last drift check found drift")
DRIFT_PSI = Gauge("farecast_drift_psi", "Population Stability Index per feature", ["feature"])
DRIFT_KS = Gauge("farecast_drift_ks_statistic", "KS statistic per target", ["target"])
MAE_INCREASE = Gauge(
    "farecast_incoming_mae_increase_ratio",
    "Relative MAE increase on the incoming month",
    ["target"],
)
TEST_MAE = Gauge("farecast_model_test_mae", "Test MAE of the latest trained model", ["target"])
STAGE_SUCCESS = Gauge(
    "farecast_pipeline_stage_success", "1 if the last run of the stage succeeded", ["stage"]
)
STAGE_DURATION = Gauge(
    "farecast_pipeline_stage_duration_seconds", "Duration of the last stage run", ["stage"]
)
STAGE_THROUGHPUT = Gauge(
    "farecast_pipeline_stage_throughput_rows_per_second",
    "Rows per second in the last run",
    ["stage"],
)
LIVE_FARE_MAE = Gauge("farecast_live_fare_mae", "Fare MAE over recent user feedback (NaN: none)")
LIVE_FEEDBACK_COUNT = Gauge(
    "farecast_live_feedback_count", "Feedback records in the live MAE window"
)
JOBS = Gauge("farecast_pipeline_jobs", "Pipeline jobs by status", ["status"])
OUT_OF_SCOPE_SHARE = Gauge(
    "farecast_out_of_scope_share",
    "Share of a month's raw trips that are out of scope (Flex Fare, payment_type 0)",
    ["month"],
)
JOB_STATES = ("queued", "running", "succeeded", "failed")

_servers_started: set[int] = set()


def start_metrics_server(port: int) -> None:
    """Serve /metrics on ``port`` (once per process; 0 disables, e.g. in tests)."""
    if not port or port in _servers_started:
        return
    start_http_server(port)
    _servers_started.add(port)
    logger.info("Prometheus metrics served on port %d", port)


def client_label(header_value: str | None, host: str | None) -> str:
    """The client a call is counted for: the session ID if sent, otherwise the source IP."""
    return (header_value or host or "unknown").strip()[:64]


class StatusRefresher:
    """Copies pipeline state (report files, database) into the gauges every few seconds."""

    def __init__(self, pipeline: PipelineStatus, store: Store, live_window: int) -> None:
        self.pipeline = pipeline
        self.store = store
        self.live_window = live_window
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._labels: dict[str, set[str]] = {}

    def _set_labelled(self, name: str, gauge: Gauge, values: dict[str, float]) -> None:
        """Set one series per label value and drop series whose label disappeared."""
        for label, value in values.items():
            gauge.labels(label).set(value)
        for stale in self._labels.get(name, set()) - set(values):
            gauge.remove(stale)
        self._labels[name] = set(values)

    def refresh_once(self) -> None:
        drift = self.pipeline.report("drift") or {}
        DRIFT_DETECTED.set(float(bool(drift.get("drift_detected", False))))
        self._set_labelled(
            "psi", DRIFT_PSI, {k: float(v) for k, v in (drift.get("feature_psi") or {}).items()}
        )
        self._set_labelled(
            "ks", DRIFT_KS, {k: float(v) for k, v in (drift.get("target_ks") or {}).items()}
        )
        self._set_labelled(
            "mae_increase",
            MAE_INCREASE,
            {
                t: float(p["mae_increase"])
                for t, p in (drift.get("performance") or {}).items()
                if p.get("mae_increase") is not None
            },
        )

        metrics = self.pipeline.report("metrics") or {}
        self._set_labelled(
            "test_mae",
            TEST_MAE,
            {t: float(metrics[t]["mae"]) for t in ("fare", "duration") if t in metrics},
        )

        runs = self.pipeline.last_run_per_stage()
        self._set_labelled(
            "stage_success",
            STAGE_SUCCESS,
            {s: 1.0 if r.get("status") == "success" else 0.0 for s, r in runs.items()},
        )
        self._set_labelled(
            "stage_duration",
            STAGE_DURATION,
            {s: float(r["duration_s"]) for s, r in runs.items() if r.get("duration_s") is not None},
        )
        self._set_labelled(
            "stage_throughput",
            STAGE_THROUGHPUT,
            {
                s: float(r["throughput_rows_per_s"])
                for s, r in runs.items()
                if r.get("throughput_rows_per_s") is not None
            },
        )

        live = self.store.live_mae(self.live_window)
        LIVE_FEEDBACK_COUNT.set(float(live["count"]))
        LIVE_FARE_MAE.set(float(live["fare_mae"]) if live["fare_mae"] is not None else math.nan)

        quality = (self.pipeline.report("data_quality") or {}).get("months") or {}
        self._set_labelled(
            "out_of_scope",
            OUT_OF_SCOPE_SHARE,
            {
                m: float(r["out_of_scope_share"])
                for m, r in quality.items()
                if r.get("out_of_scope_share") is not None
            },
        )

        counts = self.store.job_status_counts()
        self._set_labelled("jobs", JOBS, {s: float(counts.get(s, 0)) for s in JOB_STATES})

    def _loop(self) -> None:
        while not self._stop.wait(REFRESH_SECONDS):
            try:
                self.refresh_once()
            except Exception:  # a bad report file must not kill the thread
                logger.exception("Refreshing pipeline metrics failed")

    def start(self) -> None:
        """Refresh now, then every REFRESH_SECONDS in a daemon thread."""
        try:
            self.refresh_once()
        except Exception:
            logger.exception("Refreshing pipeline metrics failed")
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="metrics-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
