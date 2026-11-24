"""DVC stage ``evaluate``: test the new model and decide whether to promote it.

1. Load the challenger: the version the train stage registered and gave the
   ``@challenger`` alias (``models:/farecast@challenger``), and predict the held-out test
   week through the full pyfunc path, exactly as production would.
2. Compute overall metrics, metrics per pickup borough and per hour, and how often the
   actual value falls inside the predicted range (interval coverage).
3. Check the acceptance criteria in params.yaml ``evaluate``.
4. Compare challenger and ``@champion`` on the same test week (champion/challenger, as in
   the DA3408 MLflow lecture).
5. Promotion rule: the challenger becomes ``@champion`` only if it passes every
   acceptance criterion AND its fare MAE is no worse than the champion's. The replaced
   champion keeps a ``@previous`` alias, which makes rollback a one-step alias switch, and
   the ``@challenger`` alias is removed. A rejected challenger keeps ``@challenger`` so it
   can still be inspected.

Outputs: reports/metrics.json, reports/promotion.json (DVC metrics) and plot data in
reports/plots/ (``dvc plots show``). Everything is also logged to the training MLflow run.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from farecast.config import MODELS_DIR, REPORTS_DIR, load_params, require, resolve
from farecast.exceptions import RegistryError
from farecast.features.transform import BOROUGHS
from farecast.logging_utils import get_logger
from farecast.models.metrics import interval_coverage, regression_metrics
from farecast.models.predictors import TARGETS
from farecast.models.train import DEFAULT_TRACKING_URI, to_request_frame
from farecast.tracking import track_stage

logger = get_logger("farecast.evaluate")
PLOTS_DIR = REPORTS_DIR / "plots"


def predict(model, df: pd.DataFrame) -> pd.DataFrame:
    """Run a pyfunc model on test trips, returning its output frame."""
    out = model.predict(to_request_frame(df), params={"explain": False})
    return out.reset_index(drop=True)


def score(df: pd.DataFrame, out: pd.DataFrame) -> dict[str, Any]:
    """Overall metrics and interval coverage for both targets."""
    result = {}
    for target, column in TARGETS.items():
        result[target] = {
            **regression_metrics(df[column], out[f"{target}_estimate"]),
            "interval_coverage": round(
                interval_coverage(df[column], out[f"{target}_low"], out[f"{target}_high"]), 4
            ),
        }
    return result


def breakdowns(df: pd.DataFrame, out: pd.DataFrame, model) -> tuple[dict, pd.DataFrame]:
    """Fare MAE per pickup borough and per hour of day."""
    features = model.unwrap_python_model().features
    frame = pd.DataFrame(
        {
            "borough": features.borough_of(df["pickup_zone_id"].astype(int)).to_numpy(),
            "pickup_hour": pd.to_datetime(df["pickup_datetime"]).dt.hour.to_numpy(),
            "abs_err": (out["fare_estimate"] - df["fare_target"].to_numpy()).abs().to_numpy(),
        }
    )
    by_borough = {
        b: {"fare_mae": round(float(g["abs_err"].mean()), 3), "trips": int(len(g))}
        for b, g in frame.groupby("borough")
        if b in BOROUGHS
    }
    by_hour = (
        frame.groupby("pickup_hour")["abs_err"].mean().round(3).rename("fare_mae").reset_index()
    )
    return by_borough, by_hour


def acceptance_checks(metrics: dict, rules: dict) -> dict[str, dict]:
    """Evaluate each acceptance criterion: value, threshold and pass/fail."""
    checks = {
        "fare_mae": (metrics["fare"]["mae"], rules["max_fare_mae"], "<="),
        "duration_mae": (metrics["duration"]["mae"], rules["max_duration_mae"], "<="),
        "fare_interval_coverage": (
            metrics["fare"]["interval_coverage"],
            rules["min_interval_coverage"],
            ">=",
        ),
    }
    return {
        name: {
            "value": value,
            "threshold": threshold,
            "passed": value <= threshold if op == "<=" else value >= threshold,
        }
        for name, (value, threshold, op) in checks.items()
    }


def current_champion(client: MlflowClient, name: str, alias: str):
    """Return the model version holding ``alias``, or None if no version has it yet."""
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def load_challenger(client: MlflowClient, info: dict[str, Any], alias: str):
    """Load ``models:/<name>@challenger`` after checking it is the version this run trained."""
    name, version = info["registered_model_name"], str(info["model_version"])
    holder = current_champion(client, name, alias)
    if holder is None or str(holder.version) != version:
        found = holder.version if holder is not None else "no version"
        raise RegistryError(
            f"@{alias} points to {found}, but the train stage registered version {version}"
        )
    logger.info("Evaluating challenger v%s (models:/%s@%s)", version, name, alias)
    return mlflow.pyfunc.load_model(f"models:/{name}@{alias}")


def decide_and_promote(client, info, metrics, test_df, rules, challenger_alias) -> dict[str, Any]:
    """Compare challenger with champion, apply the promotion rule and update registry aliases."""
    name, version = info["registered_model_name"], info["model_version"]
    checks = acceptance_checks(metrics, rules)
    passed = all(c["passed"] for c in checks.values())
    champion = current_champion(client, name, rules["champion_alias"])

    champion_mae = None
    if champion is not None and champion.version != version:
        champ_model = mlflow.pyfunc.load_model(f"models:/{name}@{rules['champion_alias']}")
        champ_out = predict(champ_model, test_df)
        champion_mae = regression_metrics(test_df["fare_target"], champ_out["fare_estimate"])["mae"]
        logger.info("Champion v%s fare MAE on this test set: %.3f", champion.version, champion_mae)

    challenger_mae = metrics["fare"]["mae"]
    if not passed:
        decision, reason = "rejected", "failed acceptance criteria"
    elif champion is None:
        decision, reason = "promoted", "no champion yet"
    elif champion.version == version:
        decision, reason = "promoted", "already champion"
    elif challenger_mae <= champion_mae:
        decision, reason = (
            "promoted",
            f"fare MAE {challenger_mae:.3f} <= champion {champion_mae:.3f}",
        )
    else:
        decision, reason = (
            "rejected",
            f"fare MAE {challenger_mae:.3f} > champion {champion_mae:.3f}",
        )

    if decision == "promoted":
        if champion is not None and champion.version != version:
            client.set_registered_model_alias(name, rules["previous_alias"], champion.version)
        client.set_registered_model_alias(name, rules["champion_alias"], version)
        client.delete_registered_model_alias(name, challenger_alias)
    client.set_model_version_tag(
        name, version, "validation_status", "approved" if decision == "promoted" else "rejected"
    )
    # The drift stage reads the champion's own test errors from these tags.
    client.set_model_version_tag(name, version, "test_fare_mae", str(challenger_mae))
    client.set_model_version_tag(
        name, version, "test_duration_mae", str(metrics["duration"]["mae"])
    )
    logger.info("Model v%s %s (%s)", version, decision, reason)

    return {
        "decision": decision,
        "reason": reason,
        "model_version": version,
        "challenger_alias": challenger_alias,
        "champion_version_before": champion.version if champion else None,
        "champion_fare_mae": champion_mae,
        "challenger_fare_mae": challenger_mae,
        "acceptance": checks,
        "decided_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def main() -> None:
    params = load_params()
    rules = require(params, "evaluate")
    challenger_alias = require(params, "train.challenger_alias")
    processed = resolve(require(params, "data.processed_dir"))
    with open(MODELS_DIR / "model_info.json") as f:
        info = json.load(f)
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI", info.get("tracking_uri", DEFAULT_TRACKING_URI))
    )

    with track_stage("evaluate") as run:
        test_df = pd.read_parquet(processed / "test.parquet")
        run.set_rows(rows_in=len(test_df))
        registered = bool(info.get("registered_model_name"))
        try:
            model = (
                load_challenger(MlflowClient(), info, challenger_alias)
                if registered
                else mlflow.pyfunc.load_model(str(MODELS_DIR / "farecast_model"))
            )
        except MlflowException as exc:
            raise RegistryError(f"Model registry unavailable: {exc}") from exc
        out = predict(model, test_df)
        metrics = score(test_df, out)
        by_borough, by_hour = breakdowns(test_df, out, model)
        metrics["fare_mae_by_borough"] = by_borough
        metrics["model_version"] = info["model_version"]
        metrics["test_rows"] = len(test_df)

        PLOTS_DIR.mkdir(parents=True, exist_ok=True)
        sample = pd.DataFrame({"actual": test_df["fare_target"], "predicted": out["fare_estimate"]})
        sample.sample(n=min(2000, len(sample)), random_state=0).round(2).to_csv(
            PLOTS_DIR / "fare_pred_vs_actual.csv", index=False
        )
        by_hour.to_csv(PLOTS_DIR / "mae_by_hour.csv", index=False)

        if registered:
            try:
                promotion = decide_and_promote(
                    MlflowClient(), info, metrics, test_df, rules, challenger_alias
                )
            except MlflowException as exc:
                raise RegistryError(f"Model registry unavailable: {exc}") from exc
        else:
            promotion = {
                "decision": "skipped",
                "reason": "model was not registered",
                "acceptance": acceptance_checks(metrics, rules),
            }

        with open(REPORTS_DIR / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        with open(REPORTS_DIR / "promotion.json", "w") as f:
            json.dump(promotion, f, indent=2)

        with mlflow.start_run(run_id=info["run_id"]):
            mlflow.log_metrics({f"test_{t}_{k}": v for t in TARGETS for k, v in metrics[t].items()})
            mlflow.set_tag("promotion_decision", promotion["decision"])
            for p in (
                REPORTS_DIR / "metrics.json",
                REPORTS_DIR / "promotion.json",
                PLOTS_DIR / "fare_pred_vs_actual.csv",
                PLOTS_DIR / "mae_by_hour.csv",
            ):
                mlflow.log_artifact(str(Path(p)), artifact_path="evaluation")
        run.extra["decision"] = promotion["decision"]


if __name__ == "__main__":
    main()
