"""Shared test fixtures.

Test data is generated in memory with tests/fixtures/synthetic_tlc.py (TLC schema, small
size), so the whole suite runs offline in about a minute. Test IDs (u01, b03, ...) in the
test names match the test cases listed in docs/test_plan.md.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("METRICS_PORT", "0")  # never bind the backend metrics port in tests
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from synthetic_tlc import make_month, zone_table  # noqa: E402

from farecast.features.transform import FeatureArtifacts  # noqa: E402

AIRPORTS = [1, 132, 138]


def trips_from_raw(raw: pd.DataFrame, zones: pd.DataFrame) -> pd.DataFrame:
    """Pandas version of the featurize cleaning, enough for unit tests."""
    df = raw[
        (raw["fare_amount"] > 0)
        & (raw["trip_distance"] > 0)
        & raw["PULocationID"].between(1, 263)
        & raw["passenger_count"].notna()
    ].copy()
    duration = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    out = pd.DataFrame(
        {
            "pickup_zone_id": df["PULocationID"].astype(int),
            "dropoff_zone_id": df["DOLocationID"].astype(int),
            "pickup_datetime": df["tpep_pickup_datetime"],
            "passenger_count": df["passenger_count"].astype(int),
            "trip_distance": df["trip_distance"],
            "duration_min": duration,
            "fare_target": df["total_amount"] - df["tip_amount"],
        }
    )
    out = out[(out["duration_min"] >= 1) & (out["duration_min"] <= 180)]
    out["age_days"] = (out["pickup_datetime"].max() - out["pickup_datetime"]).dt.days
    return out.reset_index(drop=True)


def artifacts_from_trips(trips: pd.DataFrame, zones: pd.DataFrame) -> FeatureArtifacts:
    borough = dict(zip(zones["LocationID"], zones["Borough"], strict=True))
    agg = {
        "pair_count": ("fare_target", "size"),
        "pair_median_distance": ("trip_distance", "median"),
        "pair_median_duration": ("duration_min", "median"),
        "pair_median_fare": ("fare_target", "median"),
    }
    pair = trips.groupby(["pickup_zone_id", "dropoff_zone_id"]).agg(**agg).reset_index()
    pair = pair[pair["pair_count"] >= 2]
    t = trips.assign(
        pu_borough=trips["pickup_zone_id"].map(borough),
        do_borough=trips["dropoff_zone_id"].map(borough),
    )
    boro = t.groupby(["pu_borough", "do_borough"]).agg(**agg).reset_index()
    return FeatureArtifacts(
        zones=zones[["LocationID", "Borough", "Zone"]],
        pair_stats=pair,
        borough_pair_stats=boro,
        meta={
            "global_medians": {
                "pair_median_distance": float(trips["trip_distance"].median()),
                "pair_median_duration": float(trips["duration_min"].median()),
                "pair_median_fare": float(trips["fare_target"].median()),
            },
            "holidays": ["2024-01-01", "2024-01-15", "2025-01-01"],
            "airport_zone_ids": AIRPORTS,
            "train_months": ["2024-01"],
        },
    )


@pytest.fixture(scope="session")
def zones() -> pd.DataFrame:
    return zone_table()


@pytest.fixture(scope="session")
def trips(zones) -> pd.DataFrame:
    return trips_from_raw(make_month("2024-01", 8000, zones), zones)


@pytest.fixture(scope="session")
def trips_2025(zones) -> pd.DataFrame:
    return trips_from_raw(make_month("2025-01", 4000, zones), zones)


@pytest.fixture(scope="session")
def artifacts(trips, zones) -> FeatureArtifacts:
    return artifacts_from_trips(trips, zones)


@pytest.fixture(scope="session")
def trained(trips, artifacts):
    """Small LightGBM fare and duration predictors plus interval offsets."""
    from farecast.features.transform import build_model_input
    from farecast.models.predictors import LightGBMPredictor

    train, valid = trips.iloc[:6000], trips.iloc[6000:]
    X_tr, X_va = build_model_input(train, artifacts), build_model_input(valid, artifacts)
    predictors, intervals = {}, {}
    for target, col in (("fare", "fare_target"), ("duration", "duration_min")):
        p = LightGBMPredictor(
            target,
            n_estimators=60,
            learning_rate=0.1,
            num_leaves=31,
            min_child_samples=20,
            objective="regression_l1",
            early_stopping_rounds=10,
        )
        p.fit(X_tr, train[col], X_valid=X_va, y_valid=valid[col])
        predictors[target] = p
        res = valid[col].to_numpy() - p.predict(X_va)
        intervals[target] = [float(np.quantile(res, 0.1)), float(np.quantile(res, 0.9))]
    return {"predictors": predictors, "intervals": intervals, "valid": valid, "X_valid": X_va}


@pytest.fixture
def request_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pickup_zone_id": [161, 132, 50],
            "dropoff_zone_id": [132, 161, 999],
            "pickup_datetime": [
                "2025-03-14T17:30:00",
                "2024-01-01T03:00:00",
                "2025-06-01T12:00:00",
            ],
            "passenger_count": [1, 2, 1],
        }
    )
