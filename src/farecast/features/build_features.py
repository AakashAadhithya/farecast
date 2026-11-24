"""DVC stage ``featurize``: build training sets and lookup tables with Spark.

Input: clean trips from the validate stage (data/interim/trips), restricted to the
training window ``data.train_months``.

Steps:
1. Derive per-trip columns: duration in minutes and the fare target
   (total_amount - tip_amount, i.e. what the rider pays before tipping).
2. Attach pickup/drop-off boroughs with a *broadcast join* against the small zone
   lookup table, so the large trips table is never shuffled for this join.
3. Split by time at the end of the window: the last ``split.test_days`` days are the
   test set, the ``split.valid_days`` before that are validation, the rest is training.
4. Aggregate historical medians per zone pair and per borough pair on the training split
   only (never on validation or test rows, to avoid leaking their targets).
5. Sample each split down to a size that fits in memory for model training and write it
   with pandas, sorted, so identical input gives byte-identical output (DVC then skips
   retraining when nothing really changed).

Outputs (data/processed/): train.parquet, valid.parquet, test.parquet, feature_artifacts/
and reports/feature_summary.json.
"""

from __future__ import annotations

import json
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pyspark import StorageLevel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from farecast.config import REPORTS_DIR, load_params, require, resolve
from farecast.exceptions import FeatureError
from farecast.features.transform import FeatureArtifacts
from farecast.logging_utils import get_logger
from farecast.spark_utils import get_spark
from farecast.tracking import track_stage

logger = get_logger("farecast.featurize")

SAMPLE_COLUMNS = [
    "pickup_zone_id",
    "dropoff_zone_id",
    "pickup_datetime",
    "passenger_count",
    "trip_distance",
    "duration_min",
    "fare_target",
    "month",
]
HOLIDAY_YEARS = (2019, 2030)  # covers training data and any date a user may ask about


def with_trip_columns(trips: DataFrame) -> DataFrame:
    """Rename raw columns to request names and add duration and fare targets."""
    return trips.select(
        F.col("PULocationID").alias("pickup_zone_id"),
        F.col("DOLocationID").alias("dropoff_zone_id"),
        F.col("tpep_pickup_datetime").alias("pickup_datetime"),
        F.col("passenger_count"),
        F.col("trip_distance"),
        (
            (
                F.col("tpep_dropoff_datetime").cast("long")
                - F.col("tpep_pickup_datetime").cast("long")
            )
            / 60.0
        ).alias("duration_min"),
        (F.col("total_amount") - F.col("tip_amount")).alias("fare_target"),
        F.col("month"),
    ).withColumn("pickup_date", F.to_date("pickup_datetime"))


def read_zones(spark: SparkSession, raw_dir: Path) -> tuple[DataFrame, pd.DataFrame]:
    """Read the taxi zone lookup as a Spark DataFrame (for joins) and a pandas copy (artifact)."""
    path = raw_dir / "taxi_zone_lookup.csv"
    if not path.exists():
        raise FeatureError(f"Zone lookup not found: {path}")
    zones_pd = pd.read_csv(path)[["LocationID", "Borough", "Zone"]]
    zones_pd["Borough"] = zones_pd["Borough"].fillna("Unknown")
    zones_pd["Zone"] = zones_pd["Zone"].fillna("Unknown")
    return spark.createDataFrame(zones_pd), zones_pd


def add_boroughs(trips: DataFrame, zones: DataFrame) -> DataFrame:
    """Attach pickup and drop-off borough names using broadcast joins."""
    pu = F.broadcast(
        zones.select(
            F.col("LocationID").alias("pickup_zone_id"), F.col("Borough").alias("pu_borough")
        )
    )
    do = F.broadcast(
        zones.select(
            F.col("LocationID").alias("dropoff_zone_id"), F.col("Borough").alias("do_borough")
        )
    )
    return (
        trips.join(pu, "pickup_zone_id", "left")
        .join(do, "dropoff_zone_id", "left")
        .fillna({"pu_borough": "Unknown", "do_borough": "Unknown"})
    )


def assign_split(
    trips: DataFrame, valid_days: int, test_days: int
) -> tuple[DataFrame, dict[str, str]]:
    """Label each trip train/valid/test by pickup date and add ``age_days`` for recency weights."""
    max_date = trips.agg(F.max("pickup_date")).first()[0]
    if max_date is None:
        raise FeatureError("No trips in the training window")
    test_start = max_date - timedelta(days=test_days - 1)
    valid_start = test_start - timedelta(days=valid_days)
    split = (
        F.when(F.col("pickup_date") >= F.lit(test_start), "test")
        .when(F.col("pickup_date") >= F.lit(valid_start), "valid")
        .otherwise("train")
    )
    labelled = trips.withColumn("split", split).withColumn(
        "age_days", F.datediff(F.lit(max_date), F.col("pickup_date"))
    )
    window = {
        "valid_start": str(valid_start),
        "test_start": str(test_start),
        "window_end": str(max_date),
    }
    return labelled, window


def median_stats(df: DataFrame, keys: list[str]) -> DataFrame:
    """Median distance, duration and fare plus trip count per group of ``keys``."""
    return df.groupBy(*keys).agg(
        F.count("*").alias("pair_count"),
        F.percentile_approx("trip_distance", 0.5).alias("pair_median_distance"),
        F.percentile_approx("duration_min", 0.5).alias("pair_median_duration"),
        F.percentile_approx("fare_target", 0.5).alias("pair_median_fare"),
    )


def sample_to_pandas(df: DataFrame, n_available: int, n_wanted: int, seed: int) -> pd.DataFrame:
    """Uniformly sample about ``n_wanted`` rows and return them sorted (deterministic output).

    The sample is written by Spark to a temporary Parquet folder and read back with pandas,
    which is much faster than collecting rows through the Python driver.
    """
    fraction = min(1.0, n_wanted / n_available) if n_available else 0.0
    sampled = df.sample(withReplacement=False, fraction=fraction, seed=seed) if fraction < 1 else df
    columns = SAMPLE_COLUMNS + (["age_days"] if "age_days" in df.columns else [])
    with tempfile.TemporaryDirectory(prefix="farecast-sample-") as tmp:
        sampled.select(*columns).write.mode("overwrite").parquet(tmp)
        pdf = pd.read_parquet(tmp)
    sort_cols = [
        "pickup_datetime",
        "pickup_zone_id",
        "dropoff_zone_id",
        "fare_target",
        "duration_min",
    ]
    return pdf.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)


def holiday_dates() -> list[str]:
    """US federal holidays (as ISO strings) for the years the service may be asked about."""
    cal = USFederalHolidayCalendar()
    days = cal.holidays(start=f"{HOLIDAY_YEARS[0]}-01-01", end=f"{HOLIDAY_YEARS[1]}-12-31")
    return [d.date().isoformat() for d in days]


def build(spark: SparkSession, params: dict[str, Any]) -> dict[str, Any]:
    """Run the featurize stage and return the summary written to feature_summary.json."""
    train_months = require(params, "data.train_months")
    interim = resolve(require(params, "data.interim_dir")) / "trips"
    processed = resolve(require(params, "data.processed_dir"))
    raw_dir = resolve(require(params, "data.raw_dir"))
    split_p, feat_p, sample_p = (require(params, k) for k in ("split", "features", "sample"))

    trips = spark.read.parquet(str(interim)).filter(F.col("month").isin(train_months))
    zones_spark, zones_pd = read_zones(spark, raw_dir)
    trips = add_boroughs(with_trip_columns(trips), zones_spark)
    trips, window = assign_split(trips, split_p["valid_days"], split_p["test_days"])
    trips = trips.persist(StorageLevel.MEMORY_AND_DISK)

    counts = {r["split"]: r["count"] for r in trips.groupBy("split").count().collect()}
    for name in ("train", "valid", "test"):
        if counts.get(name, 0) == 0:
            raise FeatureError(f"The {name} split is empty; check data.train_months and split.*")
    logger.info("Rows per split: %s", counts)

    train_rows = trips.filter(F.col("split") == "train")
    pair_stats = (
        median_stats(train_rows, ["pickup_zone_id", "dropoff_zone_id"])
        .filter(F.col("pair_count") >= feat_p["min_pair_count"])
        .toPandas()
        .sort_values(["pickup_zone_id", "dropoff_zone_id"])
        .reset_index(drop=True)
    )
    borough_stats = (
        median_stats(train_rows, ["pu_borough", "do_borough"])
        .toPandas()
        .sort_values(["pu_borough", "do_borough"])
        .reset_index(drop=True)
    )
    g = train_rows.agg(
        F.percentile_approx("trip_distance", 0.5).alias("pair_median_distance"),
        F.percentile_approx("duration_min", 0.5).alias("pair_median_duration"),
        F.percentile_approx("fare_target", 0.5).alias("pair_median_fare"),
    ).first()
    global_medians = {k: float(g[k]) for k in g.asDict()}

    artifacts = FeatureArtifacts(
        zones=zones_pd,
        pair_stats=pair_stats,
        borough_pair_stats=borough_stats,
        meta={
            "global_medians": global_medians,
            "holidays": holiday_dates(),
            "airport_zone_ids": feat_p["airport_zone_ids"],
            "train_months": train_months,
            **window,
        },
    )
    artifacts.save(processed / "feature_artifacts")

    seed = sample_p["seed"]
    sizes = {
        "train": sample_p["train_rows"],
        "valid": sample_p["eval_rows"],
        "test": sample_p["eval_rows"],
    }
    sampled_counts = {}
    for i, (name, wanted) in enumerate(sizes.items()):
        part = trips.filter(F.col("split") == name)
        pdf = sample_to_pandas(part, counts[name], wanted, seed + i)
        pdf.to_parquet(processed / f"{name}.parquet", index=False)
        sampled_counts[name] = len(pdf)
    trips.unpersist()

    total = sum(counts.values())
    coverage = float(pair_stats["pair_count"].sum() / counts["train"]) if len(pair_stats) else 0.0
    return {
        "window_rows": total,
        "rows_per_split": counts,
        "sampled_rows": sampled_counts,
        "zone_pairs": len(pair_stats),
        "train_trips_covered_by_pair_stats": round(coverage, 4),
        "train_months": train_months,
        **window,
    }


def main() -> None:
    params = load_params()
    with track_stage("featurize") as run:
        spark = get_spark(require(params, "spark"))
        summary = build(spark, params)
        run.set_rows(rows_in=summary["window_rows"], rows_out=sum(summary["sampled_rows"].values()))
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        with open(REPORTS_DIR / "feature_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        spark.stop()


if __name__ == "__main__":
    main()
