"""Prometheus instrumentation of the backend (exposed at GET /metrics).

Two kinds of metrics:

1. Live counters and histograms updated as requests are served (traffic, latency,
   errors, predicted values, model-server latency, feedback).
2. Gauges computed at scrape time from files and the database (``StatusCollector``):
   drift statistics, test metrics, pipeline stage status/duration/throughput, live MAE
   from user feedback and the job queue. Computing them on scrape means Prometheus always
   sees the latest pipeline state without any background thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from prometheus_client import REGISTRY, Counter, Histogram, Info, disable_created_metrics
from prometheus_client.core import GaugeMetricFamily

if TYPE_CHECKING:
    from farecast_api.services.pipeline_status import PipelineStatus
    from farecast_api.services.store import Store

disable_created_metrics()

HTTP_REQUESTS = Counter(
    "farecast_http_requests_total", "HTTP requests handled", ["method", "endpoint", "status"]
)
HTTP_LATENCY = Histogram(
    "farecast_http_request_duration_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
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


class StatusCollector:
    """Custom collector: turns report files and database state into gauges on each scrape."""

    def __init__(self, pipeline: PipelineStatus, store: Store, live_window: int) -> None:
        self.pipeline = pipeline
        self.store = store
        self.live_window = live_window

    def collect(self):
        drift = self.pipeline.report("drift") or {}
        g = GaugeMetricFamily("farecast_drift_detected", "1 if the last drift check found drift")
        g.add_metric([], float(bool(drift.get("drift_detected", False))))
        yield g

        psi = GaugeMetricFamily(
            "farecast_drift_psi", "Population Stability Index per feature", labels=["feature"]
        )
        for feature, value in (drift.get("feature_psi") or {}).items():
            psi.add_metric([feature], float(value))
        yield psi

        ks = GaugeMetricFamily(
            "farecast_drift_ks_statistic", "KS statistic per target", labels=["target"]
        )
        for target, value in (drift.get("target_ks") or {}).items():
            ks.add_metric([target], float(value))
        yield ks

        perf = GaugeMetricFamily(
            "farecast_incoming_mae_increase_ratio",
            "Relative MAE increase on the incoming month",
            labels=["target"],
        )
        for target, p in (drift.get("performance") or {}).items():
            if p.get("mae_increase") is not None:
                perf.add_metric([target], float(p["mae_increase"]))
        yield perf

        metrics = self.pipeline.report("metrics") or {}
        test_mae = GaugeMetricFamily(
            "farecast_model_test_mae", "Test MAE of the latest trained model", labels=["target"]
        )
        for target in ("fare", "duration"):
            if target in metrics:
                test_mae.add_metric([target], float(metrics[target]["mae"]))
        yield test_mae

        status = GaugeMetricFamily(
            "farecast_pipeline_stage_success",
            "1 if the last run of the stage succeeded",
            labels=["stage"],
        )
        duration = GaugeMetricFamily(
            "farecast_pipeline_stage_duration_seconds",
            "Duration of the last stage run",
            labels=["stage"],
        )
        throughput = GaugeMetricFamily(
            "farecast_pipeline_stage_throughput_rows_per_second",
            "Rows per second in the last run",
            labels=["stage"],
        )
        for stage, run in self.pipeline.last_run_per_stage().items():
            status.add_metric([stage], 1.0 if run.get("status") == "success" else 0.0)
            if run.get("duration_s") is not None:
                duration.add_metric([stage], float(run["duration_s"]))
            if run.get("throughput_rows_per_s") is not None:
                throughput.add_metric([stage], float(run["throughput_rows_per_s"]))
        yield status
        yield duration
        yield throughput

        live = self.store.live_mae(self.live_window)
        live_fare = GaugeMetricFamily(
            "farecast_live_fare_mae", "Fare MAE over recent user feedback"
        )
        live_count = GaugeMetricFamily(
            "farecast_live_feedback_count", "Feedback records in the live MAE window"
        )
        live_count.add_metric([], float(live["count"]))
        if live["fare_mae"] is not None:
            live_fare.add_metric([], float(live["fare_mae"]))
        yield live_fare
        yield live_count

        jobs = GaugeMetricFamily(
            "farecast_pipeline_jobs", "Pipeline jobs by status", labels=["status"]
        )
        counts = self.store.job_status_counts()
        for state in ("queued", "running", "succeeded", "failed"):
            jobs.add_metric([state], float(counts.get(state, 0)))
        yield jobs


_collector: StatusCollector | None = None


def register_status_collector(collector: StatusCollector) -> None:
    """Register the collector once per process (tests create several apps)."""
    global _collector
    if _collector is not None:
        REGISTRY.unregister(_collector)
    REGISTRY.register(collector)
    _collector = collector
