"""DVC stage ``drift``: is the incoming month different from what the model learned?

Three kinds of evidence, each compared with a threshold in params.yaml ``drift``:

1. Feature drift (inputs). Population Stability Index (PSI) between the training data
   and the incoming month for each monitored feature:

       PSI = sum over bins of (p_new - p_train) * ln(p_new / p_train)

   Rule of thumb: < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 significant shift. FareCast's
   thresholds are tighter: they are calibrated on how much normal 2024 weeks vary
   (scripts/drift_preview.py).

2. Target drift (what riders actually paid / how long trips took). The two-sample
   Kolmogorov-Smirnov statistic: the largest gap between the two cumulative distributions
   (0 = identical, 1 = no overlap). We threshold the statistic, not the p-value, because with
   hundreds of thousands of rows even a meaningless shift has a tiny p-value.

3. Performance drift. The MAE of the model in service on the incoming month compared with
   that model's own test MAE.

The model scored is the one riders get: ``models:/farecast@champion``, with its test MAEs read
from the version tags ``test_fare_mae`` / ``test_duration_mae`` that the evaluate stage writes.
Only when no champion exists yet does the stage fall back to the local model
(models/farecast_model) and reports/metrics.json.

Output: reports/drift.json. The backend exports it as Prometheus gauges; an alert rule fires
when ``drift_detected`` is 1, and Alertmanager calls the backend, which queues retraining.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from scipy.stats import ks_2samp

from farecast.config import MODELS_DIR, REPORTS_DIR, load_params, require, resolve
from farecast.exceptions import RegistryError
from farecast.features.transform import build_model_input
from farecast.logging_utils import get_logger
from farecast.models.metrics import regression_metrics
from farecast.models.predictors import TARGETS
from farecast.models.pyfunc_model import predict_frame
from farecast.models.train import DEFAULT_TRACKING_URI
from farecast.tracking import track_stage

logger = get_logger("farecast.drift")
DISCRETE_FEATURES = {"pickup_hour", "pickup_dow", "passenger_count", "pu_borough", "do_borough"}
EPS = 1e-4
BASELINE_ROWS = 300_000


def psi_discrete(expected: pd.Series, actual: pd.Series) -> float:
    """PSI for a categorical/discrete feature, one bin per distinct value."""
    cats = sorted(set(expected.unique()) | set(actual.unique()))
    e = expected.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + EPS
    a = actual.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def psi_continuous(expected: pd.Series, actual: pd.Series, bins: int) -> float:
    """PSI for a continuous feature using quantile bins of the training distribution."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + EPS
    a = np.histogram(actual, edges)[0] / len(actual) + EPS
    return float(np.sum((a - e) * np.log(a / e)))


def baseline_sample(train_df: pd.DataFrame, half_life: float) -> pd.DataFrame:
    """The reference distribution: training rows weighted as the model saw them.

    Training gives recent trips more weight (recency half-life), so the baseline is sampled
    with the same weights. After a retrain that includes the drifted month, the baseline
    therefore reflects the new reality and the drift alert clears.
    """
    n = min(BASELINE_ROWS, len(train_df))
    if half_life and half_life > 0 and "age_days" in train_df:
        weights = np.power(0.5, train_df["age_days"].to_numpy(dtype=float) / half_life)
        # With replacement, so the sample really follows the weights (importance resampling).
        return train_df.sample(n=n, weights=weights, replace=True, random_state=0)
    return train_df.sample(n=n, random_state=0)


def _no_such_alias(exc: MlflowException) -> bool:
    text = str(exc)
    return "not found" in text.lower() or "RESOURCE_DOES_NOT_EXIST" in text


def monitored_model(client, name: str, alias: str, load=None):
    """The model in service and its own test MAEs: ``(model, test_metrics, info)``.

    ``test_metrics`` has the shape ``{"fare": {"mae": ...}, "duration": {"mae": ...}}``.
    Falls back to the local model and reports/metrics.json only when ``@alias`` does not exist
    (no champion yet); any other registry problem raises RegistryError.
    """
    load = load or mlflow.pyfunc.load_model
    try:
        version = client.get_model_version_by_alias(name, alias)
    except MlflowException as exc:
        if not _no_such_alias(exc):
            raise RegistryError(f"Model registry unavailable: {exc}") from exc
        with open(REPORTS_DIR / "metrics.json") as f:
            local_metrics = json.load(f)
        logger.warning("No @%s model yet; scoring the local model instead", alias)
        info = {
            "model_source": "models/farecast_model (local; no champion yet)",
            "champion_version": None,
            "model_version": local_metrics.get("model_version"),
        }
        return load(str(MODELS_DIR / "farecast_model")), local_metrics, info
    tags = version.tags or {}
    test_metrics = {
        target: ({"mae": float(tags[f"test_{target}_mae"])} if f"test_{target}_mae" in tags else {})
        for target in TARGETS
    }
    info = {
        "model_source": f"models:/{name}@{alias}",
        "champion_version": str(version.version),
        "model_version": str(version.version),
    }
    logger.info("Scoring the model in service: v%s (models:/%s@%s)", version.version, name, alias)
    return load(f"models:/{name}/{version.version}"), test_metrics, info


def compute_drift(train_df, incoming_df, model, test_metrics, drift_p) -> dict[str, Any]:
    """Return the full drift report for an incoming sample against the training sample."""
    python_model = model.unwrap_python_model()
    artifacts = python_model.features
    X_base = build_model_input(train_df, artifacts)
    X_new = build_model_input(incoming_df, artifacts)

    feature_psi = {}
    for feat in drift_p["monitored_features"]:
        if feat in DISCRETE_FEATURES:
            feature_psi[feat] = round(psi_discrete(X_base[feat], X_new[feat]), 4)
        else:
            feature_psi[feat] = round(
                psi_continuous(X_base[feat], X_new[feat], drift_p["psi_bins"]), 4
            )

    target_ks, target_shift = {}, {}
    for target, column in TARGETS.items():
        target_ks[target] = round(
            float(ks_2samp(train_df[column], incoming_df[column]).statistic), 4
        )
        target_shift[target] = {
            "train_median": round(float(train_df[column].median()), 3),
            "incoming_median": round(float(incoming_df[column].median()), 3),
        }

    out = predict_frame(X_new, python_model.predictors, python_model.intervals, explain=False)
    performance = {}
    for target, column in TARGETS.items():
        mae = regression_metrics(incoming_df[column], out[f"{target}_estimate"])["mae"]
        test_mae = test_metrics.get(target, {}).get("mae")
        increase = round(mae / test_mae - 1, 4) if test_mae else None
        performance[target] = {"incoming_mae": mae, "test_mae": test_mae, "mae_increase": increase}

    reasons = [
        f"PSI of {f} = {v} > {drift_p['psi_threshold']}"
        for f, v in feature_psi.items()
        if v > drift_p["psi_threshold"]
    ]
    reasons += [
        f"KS statistic of {t} = {v} > {drift_p['ks_threshold']}"
        for t, v in target_ks.items()
        if v > drift_p["ks_threshold"]
    ]
    reasons += [
        f"{t} MAE rose {100 * p['mae_increase']:.1f}% (> {100 * drift_p['max_mae_increase']:.0f}%)"
        for t, p in performance.items()
        if p["mae_increase"] is not None and p["mae_increase"] > drift_p["max_mae_increase"]
    ]
    return {
        "feature_psi": feature_psi,
        "max_feature_psi": max(feature_psi.values()) if feature_psi else 0.0,
        "target_ks": target_ks,
        "target_shift": target_shift,
        "performance": performance,
        "drift_detected": bool(reasons),
        "reasons": reasons,
        "thresholds": {
            "psi": drift_p["psi_threshold"],
            "ks": drift_p["ks_threshold"],
            "max_mae_increase": drift_p["max_mae_increase"],
        },
    }


def log_to_mlflow(report: dict[str, Any]) -> None:
    """Best effort: record the drift check as a run in the farecast-monitoring experiment."""
    try:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
        mlflow.set_experiment("farecast-monitoring")
        with mlflow.start_run(run_name=f"drift-{report['incoming_month']}"):
            mlflow.log_params(
                {
                    "incoming_month": report["incoming_month"],
                    "train_months": ",".join(report["train_months"]),
                    "champion_version": report["champion_version"],
                }
            )
            mlflow.log_metrics({f"psi_{k}": v for k, v in report["feature_psi"].items()})
            mlflow.log_metrics({f"ks_{k}": v for k, v in report["target_ks"].items()})
            mlflow.log_metric("drift_detected", int(report["drift_detected"]))
            mlflow.log_dict(report, "drift_report.json")
    except Exception as exc:  # monitoring must not fail because MLflow is down
        logger.warning("Could not log drift report to MLflow: %s", exc)


def main() -> None:
    params = load_params()
    drift_p = require(params, "drift")
    processed = resolve(require(params, "data.processed_dir"))
    month = require(params, "data.incoming_month")

    with track_stage("drift") as run:
        train_df = baseline_sample(
            pd.read_parquet(processed / "train.parquet"),
            require(params, "train.recency_half_life_days"),
        )
        incoming_df = pd.read_parquet(processed / "incoming.parquet")
        run.set_rows(rows_in=len(train_df) + len(incoming_df))
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
        model, test_metrics, info = monitored_model(
            MlflowClient(),
            require(params, "train.registered_model_name"),
            require(params, "evaluate.champion_alias"),
        )

        report = {
            "incoming_month": month,
            "train_months": require(params, "data.train_months"),
            **info,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "incoming_rows": len(incoming_df),
            **compute_drift(train_df, incoming_df, model, test_metrics, drift_p),
        }
        with open(REPORTS_DIR / "drift.json", "w") as f:
            json.dump(report, f, indent=2)
        level = logger.warning if report["drift_detected"] else logger.info
        level(
            "Drift check for %s: detected=%s %s", month, report["drift_detected"], report["reasons"]
        )
        log_to_mlflow(report)
        run.extra["drift_detected"] = report["drift_detected"]


if __name__ == "__main__":
    main()
