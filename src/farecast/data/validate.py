"""DVC stage ``validate``: ingest raw monthly files with Spark, enforce a schema and
apply data quality rules.

Steps for each month:
1. Read the Parquet file and check that every required column is present (schema check).
2. Cast columns to one fixed schema (TLC changed some types between years,
   for example passenger_count is an integer in some files and a double in others).
3. Set aside out-of-scope trips first: Flex Fare trips (payment_type 0) are pre-arranged,
   not metered street hails, and carry no passenger count or rate code. They are counted
   separately and do not count as rejections.
4. Label each in-scope row with the first quality rule it breaks (``reject_reason``).
5. Remove exact duplicate records from the clean rows (``dropDuplicates``), as in the
   DA3408 Assignment 3 cleaning steps, then write only the clean rows.
6. Great Expectations checkpoint (farecast.data.expectations) on a sample of what was
   written: a hard suite that must pass and a soft suite that only warns. Data Docs are
   built in reports/data_docs.

Outputs:
- data/interim/trips/        clean trips, partitioned by month (Parquet)
- reports/data_quality.json  rows in/out, out-of-scope rows, rejections per rule, duplicates
                             and expectation results per month (a DVC metric)
- reports/data_docs/         Great Expectations Data Docs (HTML)

Data quality gate: if any month rejects (rules + duplicates) more than
``validate.max_reject_rate`` of its in-scope rows, or a hard expectation fails, the stage
fails, which stops the whole pipeline before a model is trained on bad data.
"""

from __future__ import annotations

import json
from datetime import date
from functools import reduce
from typing import Any

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T

from farecast.config import REPORTS_DIR, load_params, require, resolve
from farecast.data.download import trip_file_name
from farecast.data.expectations import run_checkpoint, sample_month
from farecast.exceptions import DataValidationError
from farecast.logging_utils import get_logger
from farecast.spark_utils import get_spark
from farecast.tracking import track_stage

logger = get_logger("farecast.validate")

# Columns we need from the raw files and the type each is cast to.
REQUIRED_SCHEMA: dict[str, T.DataType] = {
    "tpep_pickup_datetime": T.TimestampType(),
    "tpep_dropoff_datetime": T.TimestampType(),
    "passenger_count": T.IntegerType(),
    "trip_distance": T.DoubleType(),
    "RatecodeID": T.IntegerType(),
    "PULocationID": T.IntegerType(),
    "DOLocationID": T.IntegerType(),
    "fare_amount": T.DoubleType(),
    "tip_amount": T.DoubleType(),
    "total_amount": T.DoubleType(),
}
# Present only from January 2025 onwards; filled with 0 for earlier months.
OPTIONAL_SCHEMA: dict[str, T.DataType] = {"cbd_congestion_fee": T.DoubleType()}
# Read only to decide whether a trip is in scope; not written to data/interim.
SCOPE_SCHEMA: dict[str, T.DataType] = {"payment_type": T.IntegerType()}
OUT_OF_SCOPE = "out_of_scope_flex_fare"
DATA_DOCS_DIR = REPORTS_DIR / "data_docs"

VALID_ZONE_MIN, VALID_ZONE_MAX = 1, 263  # 264 and 265 are "Unknown" / "Outside of NYC"


def month_bounds(month: str) -> tuple[date, date]:
    """Return the first day of ``month`` and the first day of the next month."""
    year, mon = (int(x) for x in month.split("-"))
    start = date(year, mon, 1)
    end = date(year + 1, 1, 1) if mon == 12 else date(year, mon + 1, 1)
    return start, end


def check_schema(df: DataFrame, month: str) -> dict[str, Any]:
    """Fail fast if a required column is missing; report extra/missing optional columns."""
    present = set(df.columns)
    missing = [c for c in {**REQUIRED_SCHEMA, **SCOPE_SCHEMA} if c not in present]
    if missing:
        raise DataValidationError(f"{month}: required columns missing from raw file: {missing}")
    return {
        "missing_optional": [c for c in OPTIONAL_SCHEMA if c not in present],
        "column_count": len(df.columns),
    }


def standardize(df: DataFrame, month: str) -> DataFrame:
    """Select the needed columns, cast them to the fixed schema and tag the month."""
    schema = {**REQUIRED_SCHEMA, **SCOPE_SCHEMA}
    cols = [F.col(name).cast(dtype).alias(name) for name, dtype in schema.items()]
    for name, dtype in OPTIONAL_SCHEMA.items():
        expr = F.col(name).cast(dtype) if name in df.columns else F.lit(0.0).cast(dtype)
        cols.append(F.coalesce(expr, F.lit(0.0)).alias(name))
    return df.select(*cols).withColumn("month", F.lit(month))


def add_reject_reason(df: DataFrame, rules: dict[str, Any], month: str) -> DataFrame:
    """Add ``reject_reason``: the name of the first rule a row breaks, or null if it is clean.

    The scope rule (``out_of_scope_flex_fare``) is checked first, so Flex Fare trips are
    always reported as out of scope rather than as null fields. After that, the order of
    the checks matters only for which reason is reported.
    """
    start, end = month_bounds(month)
    duration_min = (
        F.col("tpep_dropoff_datetime").cast("long") - F.col("tpep_pickup_datetime").cast("long")
    ) / 60.0
    speed_mph = F.col("trip_distance") / (duration_min / 60.0)
    rider_fare = F.col("total_amount") - F.col("tip_amount")
    required_null = reduce(lambda a, b: a | b, [F.col(c).isNull() for c in REQUIRED_SCHEMA])

    out_of_scope = F.col("payment_type").isin(list(rules.get("out_of_scope_payment_types", [])))
    reason = (
        F.when(out_of_scope, OUT_OF_SCOPE)
        .when(required_null, "null_required_field")
        .when(
            (F.col("tpep_pickup_datetime") < F.lit(start).cast("timestamp"))
            | (F.col("tpep_pickup_datetime") >= F.lit(end).cast("timestamp")),
            "pickup_outside_month",
        )
        .when(
            F.col("tpep_dropoff_datetime") <= F.col("tpep_pickup_datetime"), "dropoff_before_pickup"
        )
        .when(
            (duration_min < rules["min_duration_min"]) | (duration_min > rules["max_duration_min"]),
            "duration_out_of_range",
        )
        .when(
            (F.col("trip_distance") <= 0) | (F.col("trip_distance") > rules["max_distance_miles"]),
            "distance_out_of_range",
        )
        .when(speed_mph > rules["max_speed_mph"], "implausible_speed")
        .when(
            (F.col("fare_amount") < rules["min_fare"])
            | (rider_fare < rules["min_fare"])
            | (rider_fare > rules["max_fare"]),
            "fare_out_of_range",
        )
        .when(
            ~F.col("PULocationID").between(VALID_ZONE_MIN, VALID_ZONE_MAX)
            | ~F.col("DOLocationID").between(VALID_ZONE_MIN, VALID_ZONE_MAX),
            "unknown_zone",
        )
        .when(
            ~F.col("passenger_count").between(rules["min_passengers"], rules["max_passengers"]),
            "passengers_out_of_range",
        )
        .when(~F.col("RatecodeID").isin(rules["allowed_rate_codes"]), "rate_code_excluded")
    )
    return df.withColumn("reject_reason", reason)


def validate_month(spark: SparkSession, path: str, month: str, rules: dict[str, Any]):
    """Validate one monthly file; return (clean DataFrame, quality report for the month)."""
    raw = spark.read.parquet(path)
    schema_report = check_schema(raw, month)
    labelled = add_reject_reason(standardize(raw, month), rules, month)

    counts = {
        row["reject_reason"]: row["count"]
        for row in labelled.groupBy("reject_reason").count().collect()
    }
    rows_in = sum(counts.values())
    out_of_scope = counts.pop(OUT_OF_SCOPE, 0)
    passed_rules = counts.pop(None, 0)
    in_scope = rows_in - out_of_scope
    rejected = dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    clean = (
        labelled.filter(F.col("reject_reason").isNull())
        .drop("reject_reason", *SCOPE_SCHEMA)
        .dropDuplicates()
    )
    rows_out = clean.count()
    reject_rate = round(1 - rows_out / in_scope, 4) if in_scope else 1.0

    report = {
        "rows_in": rows_in,
        "out_of_scope_rows": out_of_scope,
        "out_of_scope_share": round(out_of_scope / rows_in, 4) if rows_in else 0.0,
        "in_scope_rows": in_scope,
        "rejected_by_rule": rejected,
        "duplicates_removed": passed_rules - rows_out,
        "rows_out": rows_out,
        "reject_rate": reject_rate,
        **schema_report,
    }
    logger.info(
        "%s: %d rows in, %d out of scope, %d clean (%.1f%% of in-scope rows rejected, "
        "%d duplicates removed)",
        month,
        rows_in,
        out_of_scope,
        rows_out,
        100 * reject_rate,
        report["duplicates_removed"],
    )
    return clean, report


def write_report(reports: dict[str, Any], data_docs: bool) -> dict[str, Any]:
    """Write reports/data_quality.json (also when the stage is about to fail) and return it."""
    total = {
        k: sum(r[k] for r in reports.values())
        for k in ("rows_in", "out_of_scope_rows", "in_scope_rows", "duplicates_removed", "rows_out")
    }
    summary = {
        "total_rows_in": total["rows_in"],
        "total_out_of_scope": total["out_of_scope_rows"],
        "total_in_scope": total["in_scope_rows"],
        "total_duplicates_removed": total["duplicates_removed"],
        "total_rows_out": total["rows_out"],
        "overall_reject_rate": (
            round(1 - total["rows_out"] / total["in_scope_rows"], 4)
            if total["in_scope_rows"]
            else 1.0
        ),
        "data_docs": "reports/data_docs/index.html" if data_docs else None,
        "months": reports,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_DIR / "data_quality.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    params = load_params()
    months = require(params, "data.available_months")
    rules = require(params, "validate")
    raw_dir = resolve(require(params, "data.raw_dir")) / "trips"
    out_dir = resolve(require(params, "data.interim_dir")) / "trips"

    with track_stage("validate") as run:
        spark = get_spark(require(params, "spark"))
        reports: dict[str, Any] = {}
        clean_frames = []
        for month in months:
            path = raw_dir / trip_file_name(month)
            if not path.exists():
                raise DataValidationError(f"Raw file for {month} not found: {path}")
            clean, report = validate_month(spark, str(path), month, rules)
            reports[month] = report
            clean_frames.append(clean)
        run.set_rows(
            rows_in=sum(r["rows_in"] for r in reports.values()),
            rows_out=sum(r["rows_out"] for r in reports.values()),
        )

        bad = {
            m: r["reject_rate"]
            for m, r in reports.items()
            if r["reject_rate"] > rules["max_reject_rate"]
        }
        if bad:
            write_report(reports, data_docs=False)
            raise DataValidationError(
                f"Data quality gate failed: reject rate above {rules['max_reject_rate']} "
                f"of in-scope rows for {bad}"
            )

        all_clean = reduce(DataFrame.unionByName, clean_frames)
        all_clean.write.mode("overwrite").partitionBy("month").parquet(str(out_dir))

        samples = {
            m: sample_month(spark, out_dir, m, reports[m]["rows_out"], rules["ge_sample_rows"])
            for m in months
        }
        spark.stop()
        results = run_checkpoint(samples, rules, rules["soft_expectations"], DATA_DOCS_DIR)
        for month, result in results.items():
            reports[month]["expectations"] = result
        write_report(reports, data_docs=True)

        hard_failed = [m for m, r in results.items() if not r["hard"]["success"]]
        soft_failed = [m for m, r in results.items() if not r["soft"]["success"]]
        run.extra["expectation_warnings"] = len(soft_failed)
        if soft_failed:
            logger.warning("Soft expectations failed (warning only) for %s", soft_failed)
        if hard_failed:
            raise DataValidationError(
                f"Hard expectations failed for {hard_failed}; see reports/data_docs/index.html"
            )


if __name__ == "__main__":
    main()
