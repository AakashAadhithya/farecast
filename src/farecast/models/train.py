"""DVC stage ``train`` (also the MLproject ``train`` entry point).

For each target (fare and duration) this stage trains every candidate in
``train.candidates``, logs each one as a nested MLflow run, and keeps the candidate with
the lowest validation MAE. The two winners are packaged together as one MLflow pyfunc
model (``FareCastModel``), which is

- saved locally to models/farecast_model (versioned by DVC), and
- logged to MLflow and registered as a new version of the ``farecast`` model, which gets
  the ``@challenger`` alias; the evaluate stage then compares it with ``@champion``.

MLflow autologging for scikit-learn and LightGBM (``train.autolog``) records each
candidate's estimator parameters and training metrics automatically. Besides autolog,
everything below is logged by hand (models are logged manually, as one pyfunc):
git commit and dirty flag, a fingerprint of the training data, the training window,
the DVC pipeline run ID, validation metrics of every candidate, prediction-interval
offsets, feature importance (table and chart), the data quality and feature reports,
and params.yaml itself.

Command-line options override params.yaml, so the MLproject can run quick experiments:
    mlflow run . -e train -P num_leaves=63 -P learning_rate=0.05 --env-manager local
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.lightgbm  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow  # noqa: E402
import sklearn  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

from farecast import __version__  # noqa: E402
from farecast.config import (
    MODELS_DIR,
    PARAMS_PATH,
    PROJECT_ROOT,
    REPORTS_DIR,
    load_params,
    require,
    resolve,
)  # noqa: E402
from farecast.exceptions import RegistryError, TrainingError  # noqa: E402
from farecast.features.transform import (
    REQUEST_COLUMNS,
    FeatureArtifacts,
    build_model_input,
)  # noqa: E402
from farecast.logging_utils import get_logger  # noqa: E402
from farecast.models.metrics import interval_coverage, regression_metrics  # noqa: E402
from farecast.models.predictors import TARGETS, LightGBMPredictor, make_predictor  # noqa: E402
from farecast.models.pyfunc_model import FareCastModel, predict_frame  # noqa: E402
from farecast.tracking import directory_fingerprint, git_info, track_stage  # noqa: E402

logger = get_logger("farecast.train")
DEFAULT_TRACKING_URI = "http://localhost:5000"


def parse_args(argv: list[str] | None, train_params: dict[str, Any]) -> dict[str, Any]:
    """Merge command-line overrides into the ``train`` section of params.yaml."""
    lgb_p = train_params["lightgbm"]
    parser = argparse.ArgumentParser(description="Train FareCast candidate models")
    parser.add_argument("--n_estimators", type=int, default=lgb_p["n_estimators"])
    parser.add_argument("--learning_rate", type=float, default=lgb_p["learning_rate"])
    parser.add_argument("--num_leaves", type=int, default=lgb_p["num_leaves"])
    parser.add_argument(
        "--recency_half_life_days", type=float, default=train_params["recency_half_life_days"]
    )
    parser.add_argument(
        "--register", type=int, default=1, help="1 = register in the model registry"
    )
    args = parser.parse_args(argv)

    merged = json.loads(json.dumps(train_params))  # deep copy
    merged["lightgbm"].update(
        n_estimators=args.n_estimators, learning_rate=args.learning_rate, num_leaves=args.num_leaves
    )
    merged["recency_half_life_days"] = args.recency_half_life_days
    merged["register"] = bool(args.register)
    return merged


def recency_weights(age_days: pd.Series, half_life: float) -> np.ndarray | None:
    """Exponential decay weights: a trip ``half_life`` days older counts half as much."""
    if not half_life or half_life <= 0:
        return None
    return np.power(0.5, age_days.to_numpy(dtype=float) / half_life)


def to_request_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the four request columns, with the timestamp as an ISO string (as the API sends it)."""
    out = df[REQUEST_COLUMNS].copy()
    out["pickup_datetime"] = pd.to_datetime(out["pickup_datetime"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    out["pickup_zone_id"] = out["pickup_zone_id"].astype("int64")
    out["dropoff_zone_id"] = out["dropoff_zone_id"].astype("int64")
    out["passenger_count"] = out["passenger_count"].astype("int64")
    return out


def pip_requirements() -> list[str]:
    """Exact library versions the served model needs (pickles must match these)."""
    return [
        f"mlflow=={mlflow.__version__}",
        f"lightgbm=={lightgbm.__version__}",
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
        f"pyarrow=={pyarrow.__version__}",
    ]


def log_feature_importance(predictor: LightGBMPredictor, target: str, out_dir: Path) -> None:
    """Log LightGBM gain importance as a CSV table and a bar chart."""
    imp = predictor.feature_importance()
    csv_path = out_dir / f"{target}_feature_importance.csv"
    imp.rename("gain").to_csv(csv_path, index_label="feature")
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.iloc[::-1].plot.barh(ax=ax, color="#2a6f97")
    ax.set_title(f"Feature importance (gain) - {target} model")
    ax.set_xlabel("Total gain")
    fig.tight_layout()
    png_path = out_dir / f"{target}_feature_importance.png"
    fig.savefig(png_path, dpi=120)
    plt.close(fig)
    mlflow.log_artifact(str(csv_path), artifact_path="feature_importance")
    mlflow.log_artifact(str(png_path), artifact_path="feature_importance")


def log_new_params(already: dict[str, str], params: dict[str, Any]) -> None:
    """Log the parameters that are not on the active run yet."""
    mlflow.log_params({k: v for k, v in params.items() if k not in already})


def enable_autolog(enabled: bool) -> None:
    """Autolog estimator parameters and training metrics (not models: one pyfunc is logged)."""
    if not enabled:
        return
    options = {"log_models": False, "log_datasets": False, "silent": True}
    mlflow.sklearn.autolog(**options)
    mlflow.lightgbm.autolog(**options)
    logger.info("MLflow autologging enabled for scikit-learn and LightGBM")


def train_target(target, X_train, y_train, w, X_valid, y_valid, train_params) -> tuple[Any, dict]:
    """Train all candidates for one target; return the best predictor and a results table."""
    results = {}
    best, best_mae = None, float("inf")
    for name in train_params["candidates"]:
        with mlflow.start_run(run_name=f"{target}-{name}", nested=True):
            start = time.perf_counter()
            predictor = make_predictor(name, target, train_params)
            predictor.fit(X_train, y_train, sample_weight=w, X_valid=X_valid, y_valid=y_valid)
            fit_seconds = time.perf_counter() - start
            metrics = regression_metrics(y_valid, predictor.predict(X_valid), prefix="valid_")
            mlflow.set_tags({"target": target, "candidate": name})
            mlflow.log_params({f"{k}": v for k, v in predictor.params().items()})
            mlflow.log_metrics({**metrics, "fit_seconds": round(fit_seconds, 2)})
        results[name] = {**metrics, "fit_seconds": round(fit_seconds, 2)}
        logger.info(
            "%s / %s: valid MAE %.3f (%.1fs)", target, name, metrics["valid_mae"], fit_seconds
        )
        if metrics["valid_mae"] < best_mae:
            best, best_mae = predictor, metrics["valid_mae"]
    if best is None:
        raise TrainingError(f"No candidate trained for target {target}")
    return best, results


def main(argv: list[str] | None = None) -> None:
    params = load_params()
    train_params = parse_args(argv, require(params, "train"))
    processed = resolve(require(params, "data.processed_dir"))
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)

    with track_stage("train") as run:
        artifacts = FeatureArtifacts.load(processed / "feature_artifacts")
        train_df = pd.read_parquet(processed / "train.parquet")
        valid_df = pd.read_parquet(processed / "valid.parquet")
        run.set_rows(rows_in=len(train_df) + len(valid_df))

        X_train = build_model_input(train_df, artifacts)
        X_valid = build_model_input(valid_df, artifacts)
        weights = recency_weights(train_df["age_days"], train_params["recency_half_life_days"])

        try:
            # Under `mlflow run` the project run (MLFLOW_RUN_ID) already fixes the experiment
            # (choose it with --experiment-name); switching would make MLflow refuse the run.
            if not os.environ.get("MLFLOW_RUN_ID"):
                mlflow.set_experiment(train_params["experiment_name"])
            else:
                mlflow.get_run(os.environ["MLFLOW_RUN_ID"])  # reachability check
        except Exception as exc:  # the server is down or unreachable
            raise RegistryError(f"Cannot reach MLflow at {tracking_uri}: {exc}") from exc
        enable_autolog(bool(train_params.get("autolog", True)))

        window = artifacts.meta.get("train_months", [])
        run_name = f"train-{window[0]}-to-{window[-1]}" if window else "train"
        with mlflow.start_run(run_name=run_name) as parent, tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mlflow.set_tags(
                {
                    **git_info(),
                    "farecast_version": __version__,
                    "pipeline_run_id": os.environ.get("FARECAST_PIPELINE_RUN_ID", "manual"),
                    "data_fingerprint": directory_fingerprint(processed / "train.parquet"),
                    "train_window": ",".join(window),
                }
            )
            # Under `mlflow run` the project already logged its -P values (as typed, e.g. "30"),
            # and MLflow refuses to change a logged parameter (e.g. to "30.0"): skip those.
            already = mlflow.get_run(parent.info.run_id).data.params
            log_new_params(
                already,
                {
                    "train_months": ",".join(window),
                    "train_rows": len(train_df),
                    "valid_rows": len(valid_df),
                    "recency_half_life_days": train_params["recency_half_life_days"],
                    "candidates": ",".join(train_params["candidates"]),
                    "autolog": bool(train_params.get("autolog", True)),
                    **{f"lgbm_{k}": v for k, v in train_params["lightgbm"].items()},
                },
            )
            for report in ("data_quality.json", "feature_summary.json"):
                if (REPORTS_DIR / report).exists():
                    mlflow.log_artifact(str(REPORTS_DIR / report), artifact_path="reports")
            if PARAMS_PATH.exists():
                mlflow.log_artifact(str(PARAMS_PATH), artifact_path="config")

            predictors, candidate_results, intervals, summary = {}, {}, {}, {}
            q_lo, q_hi = train_params["interval_quantiles"]
            for target, column in TARGETS.items():
                best, results = train_target(
                    target,
                    X_train,
                    train_df[column],
                    weights,
                    X_valid,
                    valid_df[column],
                    train_params,
                )
                predictors[target] = best
                candidate_results[target] = results
                residuals = valid_df[column].to_numpy() - best.predict(X_valid)
                intervals[target] = [
                    float(np.quantile(residuals, q_lo)),
                    float(np.quantile(residuals, q_hi)),
                ]
                summary[target] = {"selected_model": best.name, **results[best.name]}
                mlflow.log_param(f"{target}_selected_model", best.name)
                mlflow.log_metrics({f"{target}_{k}": v for k, v in results[best.name].items()})
                if isinstance(best, LightGBMPredictor):
                    log_feature_importance(best, target, tmp_dir)

            valid_out = predict_frame(X_valid, predictors, intervals)
            coverage = {
                t: round(
                    interval_coverage(valid_df[c], valid_out[f"{t}_low"], valid_out[f"{t}_high"]), 4
                )
                for t, c in TARGETS.items()
            }
            mlflow.log_metrics({f"{t}_valid_interval_coverage": v for t, v in coverage.items()})
            mlflow.log_dict(candidate_results, "candidate_comparison.json")

            bundle_path = tmp_dir / "bundle.joblib"
            joblib.dump(
                {
                    "predictors": predictors,
                    "intervals": intervals,
                    "meta": {
                        "run_id": parent.info.run_id,  # returned with every prediction
                        "train_months": window,
                        "farecast_version": __version__,
                        "selected": {t: p.name for t, p in predictors.items()},
                    },
                },
                bundle_path,
            )
            model_artifacts = {
                "bundle": str(bundle_path),
                "feature_artifacts": str(processed / "feature_artifacts"),
            }
            example = to_request_frame(valid_df.head(3))
            example_out = FareCastModel()
            example_out.predictors, example_out.intervals, example_out.features = (
                predictors,
                intervals,
                artifacts,
            )
            example_out.meta = {"run_id": parent.info.run_id}
            signature = infer_signature(
                example, example_out.predict(None, example), params={"explain": True}
            )
            model_kwargs = {
                "python_model": FareCastModel(),
                "artifacts": model_artifacts,
                "code_paths": [str(PROJECT_ROOT / "src" / "farecast")],
                "signature": signature,
                "input_example": example,
                "pip_requirements": pip_requirements(),
            }

            # Pipeline runs (register=1) write the DVC-tracked model; ad-hoc MLproject
            # experiments (register=0) write elsewhere so they never overwrite it.
            local_model_dir = MODELS_DIR / (
                "farecast_model" if train_params["register"] else "experiment_model"
            )
            if local_model_dir.exists():
                shutil.rmtree(local_model_dir)
            mlflow.pyfunc.save_model(path=str(local_model_dir), **model_kwargs)

            registered_name = (
                train_params["registered_model_name"] if train_params["register"] else None
            )
            info = mlflow.pyfunc.log_model(
                name="model", registered_model_name=registered_name, **model_kwargs
            )
            challenger_alias = train_params.get("challenger_alias", "challenger")
            if registered_name:
                MlflowClient().set_registered_model_alias(
                    registered_name, challenger_alias, str(info.registered_model_version)
                )
            model_info = {
                "run_id": parent.info.run_id,
                "experiment_id": parent.info.experiment_id,
                "model_uri": info.model_uri,
                "registered_model_name": registered_name,
                "model_version": str(info.registered_model_version) if registered_name else None,
                "challenger_alias": challenger_alias if registered_name else None,
                "train_months": window,
                "selected_models": {t: p.name for t, p in predictors.items()},
                "tracking_uri": tracking_uri,
            }
            logger.info(
                "Logged model run %s, %s",
                parent.info.run_id,
                (
                    f"registered version {model_info['model_version']} (@{challenger_alias})"
                    if registered_name
                    else "not registered"
                ),
            )

        run.set_rows(rows_out=len(valid_df))
        run.extra["model_version"] = model_info["model_version"]
        if not train_params["register"]:
            logger.info("Experiment run finished (not registered, pipeline outputs untouched)")
            return
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(MODELS_DIR / "model_info.json", "w") as f:
            json.dump(model_info, f, indent=2)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(REPORTS_DIR / "train_metrics.json", "w") as f:
            json.dump(
                {**summary, "valid_interval_coverage": coverage, "candidates": candidate_results},
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
