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
    "out_of_scope_payment_types": [0],
    "max_reject_rate": 0.3,
    "ge_sample_rows": 100000,
}
SOFT_BOUNDS = {  # synthetic trips are longer and dearer than real ones
    "rider_fare_mean": [10.0, 80.0],
    "trip_distance_median": [2.0, 20.0],
    "passenger_count_mean": [1.0, 3.0],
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
    assert "payment_type" not in clean.columns
    assert clean.filter("fare_amount < 3 or trip_distance <= 0").count() == 0


def test_i08_flex_fare_out_of_scope_and_duplicates_removed(spark, raw_dir):
    """Flex Fare trips are set aside first (not rejected); exact duplicates are dropped and
    count toward the reject rate, which is computed on in-scope rows only."""
    from farecast.data.validate import OUT_OF_SCOPE, validate_month

    path = str(raw_dir / "trips" / "yellow_tripdata_2025-01.parquet")
    clean, report = validate_month(spark, path, "2025-01", RULES)
    assert 0.12 < report["out_of_scope_share"] < 0.18
    assert OUT_OF_SCOPE not in report["rejected_by_rule"]
    assert report["in_scope_rows"] == report["rows_in"] - report["out_of_scope_rows"]
    assert report["duplicates_removed"] > 0
    assert clean.count() == clean.dropDuplicates().count()
    expected = 1 - report["rows_out"] / report["in_scope_rows"]
    assert (
        report["reject_rate"] == pytest.approx(expected, abs=1e-4) and report["reject_rate"] < 0.1
    )

    # Without the scope rule the same rows count as null fields and inflate the reject rate.
    _, unscoped = validate_month(
        spark, path, "2025-01", {**RULES, "out_of_scope_payment_types": []}
    )
    assert unscoped["out_of_scope_rows"] == 0
    assert unscoped["rejected_by_rule"]["null_required_field"] >= report["out_of_scope_rows"]
    assert unscoped["reject_rate"] > report["reject_rate"] + 0.1


def test_i09_expectations_checkpoint_and_data_docs(spark, raw_dir, tmp_path):
    """Clean output passes the hard suite and Data Docs are built; broken data fails it."""
    from farecast.data.expectations import add_rider_fare, run_checkpoint, sample_month
    from farecast.data.validate import validate_month

    interim = tmp_path / "interim"
    clean, report = validate_month(
        spark, str(raw_dir / "trips" / "yellow_tripdata_2024-02.parquet"), "2024-02", RULES
    )
    clean.write.partitionBy("month").parquet(str(interim))
    sample = sample_month(spark, interim, "2024-02", report["rows_out"], 100000)
    assert len(sample) == report["rows_out"] and "rider_fare" in sample.columns

    broken = sample.copy()
    broken.loc[:5, "PULocationID"] = 999
    broken.loc[:5, "rider_fare"] = -1.0
    docs = tmp_path / "data_docs"
    results = run_checkpoint({"2024-02": sample, "2024-03": broken}, RULES, SOFT_BOUNDS, docs)
    assert results["2024-02"]["hard"]["success"] and results["2024-02"]["soft"]["success"]
    failed = {f["column"] for f in results["2024-03"]["hard"]["failed"]}
    assert not results["2024-03"]["hard"]["success"] and {"PULocationID", "rider_fare"} <= failed
    tight = run_checkpoint(
        {"2024-02": add_rider_fare(sample.drop(columns="rider_fare"))},
        RULES,
        {**SOFT_BOUNDS, "rider_fare_mean": [1.0, 2.0]},
        tmp_path / "docs2",
    )
    assert tight["2024-02"]["hard"]["success"] and not tight["2024-02"]["soft"]["success"]
    assert (docs / "index.html").exists() and (docs / "validations").is_dir()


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
