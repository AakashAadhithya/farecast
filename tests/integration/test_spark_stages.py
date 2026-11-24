"""Integration tests: the Spark validate and featurize stages on synthetic TLC files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fixtures"))
from synthetic_tlc import write_dataset  # noqa: E402

pytestmark = [pytest.mark.spark, pytest.mark.integration]

RULES = {
    "min_duration_min": 1.0,
    "max_duration_min": 180.0,
    "max_distance_miles": 100.0,
    "min_fare": 3.0,
    "max_fare": 500.0,
    "max_speed_mph": 80.0,
    "min_passengers": 1,
    "max_passengers": 6,
    "allowed_rate_codes": [1, 2],
    "max_reject_rate": 0.3,
}


@pytest.fixture(scope="module")
def spark():
    from farecast.spark_utils import get_spark

    session = get_spark(
        {
            "app_name": "farecast-tests",
            "master": "local[2]",
            "driver_memory": "1g",
            "shuffle_partitions": 4,
        }
    )
    yield session
    session.stop()


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    write_dataset(d, ["2024-01", "2024-02", "2025-01"], rows=4000)
    return d


def test_i01_validate_rejects_bad_rows(spark, raw_dir):
    """Every injected bad row is rejected with a named rule; clean rows keep the fixed schema."""
    from farecast.data.validate import validate_month

    clean, report = validate_month(
        spark, str(raw_dir / "trips" / "yellow_tripdata_2024-01.parquet"), "2024-01", RULES
    )
    assert report["rows_in"] == 4000
    assert 0 < report["reject_rate"] < 0.2
    for rule in (
        "fare_out_of_range",
        "distance_out_of_range",
        "unknown_zone",
        "null_required_field",
    ):
        assert report["rejected_by_rule"].get(rule, 0) > 0, rule
    rows = clean.count()
    assert rows == report["rows_out"]
    assert dict(clean.dtypes)["passenger_count"] == "int"
    assert clean.filter("fare_amount < 3 or trip_distance <= 0").count() == 0


def test_i02_schema_change_between_years_is_handled(spark, raw_dir):
    """2025 files (different column types, extra fee column) validate into the same schema."""
    from farecast.data.validate import validate_month

    clean, _ = validate_month(
        spark, str(raw_dir / "trips" / "yellow_tripdata_2025-01.parquet"), "2025-01", RULES
    )
    old, _ = validate_month(
        spark, str(raw_dir / "trips" / "yellow_tripdata_2024-01.parquet"), "2024-01", RULES
    )
    assert clean.dtypes == old.dtypes
    assert clean.agg({"cbd_congestion_fee": "max"}).first()[0] > 0


def test_i03_missing_required_column_fails(spark, tmp_path):
    from farecast.data.validate import check_schema
    from farecast.exceptions import DataValidationError

    df = spark.createDataFrame(pd.DataFrame({"trip_distance": [1.0]}))
    with pytest.raises(DataValidationError, match="required columns missing"):
        check_schema(df, "2024-01")


def test_i04_featurize_builds_splits_and_artifacts(spark, raw_dir, tmp_path):
    """featurize writes non-empty train/valid/test sets and lookup tables; splits do not overlap in time."""
    from pyspark.sql import DataFrame

    from farecast.data.validate import validate_month
    from farecast.features.build_features import build
    from farecast.features.transform import FeatureArtifacts

    interim = tmp_path / "interim" / "trips"
    frames = [
        validate_month(spark, str(raw_dir / "trips" / f"yellow_tripdata_{m}.parquet"), m, RULES)[0]
        for m in ("2024-01", "2024-02")
    ]
    frames[0].unionByName(frames[1]).write.partitionBy("month").parquet(str(interim))
    processed = tmp_path / "processed"
    processed.mkdir()
    params = {
        "data": {
            "train_months": ["2024-01", "2024-02"],
            "interim_dir": str(tmp_path / "interim"),
            "processed_dir": str(processed),
            "raw_dir": str(raw_dir),
        },
        "split": {"valid_days": 5, "test_days": 5},
        "features": {"min_pair_count": 2, "airport_zone_ids": [1, 132, 138]},
        "sample": {"seed": 1, "train_rows": 3000, "eval_rows": 500},
    }
    summary = build(spark, params)
    assert all(summary["rows_per_split"][s] > 0 for s in ("train", "valid", "test"))
    train = pd.read_parquet(processed / "train.parquet")
    test = pd.read_parquet(processed / "test.parquet")
    assert train["pickup_datetime"].max() < test["pickup_datetime"].min()
    assert {"fare_target", "duration_min", "age_days"} <= set(train.columns)
    artifacts = FeatureArtifacts.load(processed / "feature_artifacts")
    assert len(artifacts.pair_stats) > 0 and "global_medians" in artifacts.meta
    assert isinstance(frames[0], DataFrame)
