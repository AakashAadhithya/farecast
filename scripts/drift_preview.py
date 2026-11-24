"""Read-only drift calibration: how much do the drift statistics move on normal data?

Nothing is written (params.yaml, reports/, dvc.lock and the model registry are untouched).
It reads data/processed (train/valid/test samples), data/interim (clean months),
models/farecast_model and params.yaml, and prints:

1. A noise reference from normal 2024 data:
   - each 7-day block of the training sample against the rest of it: fare KS (duration KS
     shown too) and the PSI of every monitored feature;
   - the MAE change of the current model from the validation week to the test week.
2. Suggested thresholds: 25% above the largest normal variation.
3. A preview of 2025-01, 2025-02 and 2025-03 against the current and the suggested
   thresholds, computed exactly as the drift stage does (recency-weighted baseline).

Usage (from the project root):  python scripts/drift_preview.py [2025-01 2025-02 2025-03]
"""

from __future__ import annotations

import argparse
import math

import mlflow
import pandas as pd
import pyarrow.dataset as ds
from scipy.stats import ks_2samp

from farecast.config import MODELS_DIR, load_params, require, resolve
from farecast.features.transform import build_model_input
from farecast.models.metrics import regression_metrics
from farecast.models.predictors import TARGETS
from farecast.models.pyfunc_model import predict_frame
from farecast.monitoring.drift import (
    DISCRETE_FEATURES,
    baseline_sample,
    compute_drift,
    psi_continuous,
    psi_discrete,
)

PREVIEW_MONTHS = ["2025-01", "2025-02", "2025-03"]
MARGIN = 1.25  # suggested threshold = 25% above the largest normal variation
INTERIM_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "passenger_count",
    "trip_distance",
    "total_amount",
    "tip_amount",
]


def psi(feature: str, expected: pd.Series, actual: pd.Series, bins: int) -> float:
    if feature in DISCRETE_FEATURES:
        return psi_discrete(expected, actual)
    return psi_continuous(expected, actual, bins)


def round_up(value: float, digits: int = 3) -> float:
    factor = 10**digits
    return math.ceil(value * factor) / factor


def weekly_noise(train: pd.DataFrame, X: pd.DataFrame, drift_p: dict) -> pd.DataFrame:
    """Each full 7-day block of the training sample against all other training rows."""
    when = pd.to_datetime(train["pickup_datetime"])
    block = ((when - when.min().normalize()).dt.days // 7).to_numpy()
    sizes = pd.Series(block).value_counts()
    rows = []
    for b in sorted(sizes.index):
        if sizes[b] < 0.5 * sizes.median():  # a partial block at the end of the window
            continue
        week, rest = block == b, block != b
        record = {
            "week_start": (when.min().normalize() + pd.Timedelta(days=7 * int(b))).date(),
            "rows": int(week.sum()),
        }
        for target, column in TARGETS.items():
            record[f"{target}_ks"] = float(
                ks_2samp(train.loc[week, column], train.loc[rest, column]).statistic
            )
        for feat in drift_p["monitored_features"]:
            record[f"psi_{feat}"] = psi(
                feat, X.loc[rest, feat], X.loc[week, feat], drift_p["psi_bins"]
            )
        rows.append(record)
    return pd.DataFrame(rows)


def mae_change(model, valid: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Test-week MAE relative to validation-week MAE, per target, for the current model."""
    python_model = model.unwrap_python_model()
    out = {}
    for name, df in (("valid", valid), ("test", test)):
        X = build_model_input(df, python_model.features)
        pred = predict_frame(X, python_model.predictors, python_model.intervals, explain=False)
        for target, column in TARGETS.items():
            out.setdefault(target, {})[name] = regression_metrics(
                df[column], pred[f"{target}_estimate"]
            )["mae"]
    for target in out:
        out[target]["change"] = out[target]["test"] / out[target]["valid"] - 1
    return out


def incoming_sample(interim_dir, month: str, n_rows: int, seed: int) -> pd.DataFrame:
    """A sample of one clean month with the same columns the prepare_incoming stage builds."""
    table = ds.dataset(str(interim_dir), format="parquet", partitioning="hive").to_table(
        columns=INTERIM_COLUMNS, filter=ds.field("month") == month
    )
    raw = table.to_pandas()
    if len(raw) > n_rows:
        raw = raw.sample(n=n_rows, random_state=seed)
    pickup = pd.to_datetime(raw["tpep_pickup_datetime"])
    return pd.DataFrame(
        {
            "pickup_zone_id": raw["PULocationID"].astype(int),
            "dropoff_zone_id": raw["DOLocationID"].astype(int),
            "pickup_datetime": pickup,
            "passenger_count": raw["passenger_count"].astype(int),
            "trip_distance": raw["trip_distance"],
            "duration_min": (
                pd.to_datetime(raw["tpep_dropoff_datetime"]) - pickup
            ).dt.total_seconds()
            / 60.0,
            "fare_target": raw["total_amount"] - raw["tip_amount"],
        }
    ).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift noise reference and month preview")
    parser.add_argument("months", nargs="*", default=PREVIEW_MONTHS, help="months to preview")
    preview_months = parser.parse_args(argv).months
    params = load_params()
    drift_p = require(params, "drift")
    processed = resolve(require(params, "data.processed_dir"))
    interim = resolve(require(params, "data.interim_dir")) / "trips"
    model = mlflow.pyfunc.load_model(str(MODELS_DIR / "farecast_model"))
    features = model.unwrap_python_model().features

    train = pd.read_parquet(processed / "train.parquet")
    valid = pd.read_parquet(processed / "valid.parquet")
    test = pd.read_parquet(processed / "test.parquet")
    X_train = build_model_input(train, features)

    print("=" * 78)
    print("1. Noise reference: normal 2024 data")
    print("=" * 78)
    weeks = weekly_noise(train, X_train, drift_p)
    psi_cols = [c for c in weeks.columns if c.startswith("psi_")]
    weeks["max_psi"] = weeks[psi_cols].max(axis=1)
    weeks["max_psi_feature"] = weeks[psi_cols].idxmax(axis=1).str.removeprefix("psi_")
    print(f"Each 7-day block of the training sample ({len(train):,} rows) vs the rest:")
    print(
        weeks[["week_start", "rows", "fare_ks", "duration_ks", "max_psi", "max_psi_feature"]]
        .round(4)
        .to_string(index=False)
    )
    top_ks = weeks.loc[weeks["fare_ks"].idxmax()]
    top_psi = weeks.loc[weeks["max_psi"].idxmax()]
    print(
        f"\nLargest weekly fare KS:      {top_ks['fare_ks']:.4f} (week of {top_ks['week_start']})"
    )
    print(f"Largest weekly duration KS:  {weeks['duration_ks'].max():.4f}")
    print(
        f"Largest weekly feature PSI:  {top_psi['max_psi']:.4f} "
        f"({top_psi['max_psi_feature']}, week of {top_psi['week_start']})"
    )
    changes = mae_change(model, valid, test)
    for target, c in changes.items():
        print(
            f"{target:8} MAE: valid week {c['valid']:.3f} -> test week {c['test']:.3f} "
            f"({100 * c['change']:+.1f}%)"
        )
    largest_mae = max(c["change"] for c in changes.values())

    print("\n" + "=" * 78)
    print("2. Suggested thresholds (25% above the largest normal variation)")
    print("=" * 78)
    suggested = {
        "psi_threshold": round_up(MARGIN * float(top_psi["max_psi"])),
        "ks_threshold": round_up(MARGIN * float(top_ks["fare_ks"])),
        "max_mae_increase": round_up(MARGIN * largest_mae),
    }
    for key, value in suggested.items():
        print(f"  {key:18} current {drift_p[key]:<8} suggested {value}")
    if weeks["duration_ks"].max() > suggested["ks_threshold"]:
        print(
            "  note: the drift stage applies ks_threshold to the duration KS too, and normal "
            f"weeks reach {weeks['duration_ks'].max():.4f} there."
        )

    print("\n" + "=" * 78)
    print("3. Preview of 2025 months (same computation as the drift stage)")
    print("=" * 78)
    half_life = require(params, "train.recency_half_life_days")
    baseline = baseline_sample(train, half_life)
    test_metrics = {t: {"mae": changes[t]["test"]} for t in TARGETS}
    n_rows, seed = require(params, "sample.incoming_rows"), require(params, "sample.seed") + 100
    variants = {"current": drift_p, "suggested": {**drift_p, **suggested}}
    for month in preview_months:
        incoming = incoming_sample(interim, month, n_rows, seed)
        print(f"\n{month}: {len(incoming):,} sampled clean trips")
        reports = {
            k: compute_drift(baseline, incoming, model, test_metrics, p)
            for k, p in variants.items()
        }
        r = reports["current"]
        top_feature = max(r["feature_psi"], key=r["feature_psi"].get)
        print(
            f"  max PSI {r['max_feature_psi']:.4f} ({top_feature})   "
            f"fare KS {r['target_ks']['fare']:.4f}   duration KS {r['target_ks']['duration']:.4f}"
        )
        print(
            "  MAE change vs test week: "
            + ", ".join(f"{t} {100 * p['mae_increase']:+.1f}%" for t, p in r["performance"].items())
        )
        for name, report in reports.items():
            verdict = "DRIFT" if report["drift_detected"] else "no drift"
            reasons = "; ".join(report["reasons"]) or "-"
            print(f"  {name:9} thresholds -> {verdict:8} {reasons}")


if __name__ == "__main__":
    main()
