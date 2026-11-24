"""Great Expectations checkpoint for the validate stage (DA3408 Module 2, Lecture 3).

After the validate stage has written the clean trips to data/interim, a sample of each
month (``validate.ge_sample_rows``) is checked against two expectation suites:

- ``trips_hard``: properties the cleaning rules guarantee. If any fails, the cleaning code
  or the data is broken and the pipeline stops (the stage fails).
    * the exact column set, no nulls in key columns, zone IDs 1-263,
    * passenger count, trip distance and rider fare inside the params.yaml limits,
    * rate code in the allowed set, drop-off strictly after pickup.
- ``trips_soft``: typical values for a month (mean rider fare, median distance, mean
  passengers between the bounds in ``validate.soft_expectations``). A failure is only a
  warning: the data is valid, but something about the month changed and is worth a look.

The results go into reports/data_quality.json (per month) and into Data Docs, the HTML
report Great Expectations builds, in reports/data_docs (served by the backend at /data-docs).

The context is ephemeral (nothing but the Data Docs is written) and GX usage analytics are
switched off.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("GX_ANALYTICS_ENABLED", "false")

import great_expectations as gx  # noqa: E402
from great_expectations.data_context.types.base import ProgressBarsConfig  # noqa: E402

from farecast.logging_utils import get_logger  # noqa: E402

logger = get_logger("farecast.expectations")

HARD_SUITE, SOFT_SUITE = "trips_hard", "trips_soft"
DOCS_SITE = "farecast_data_docs"
SAMPLE_SEED = 7
ZONE_MIN, ZONE_MAX = 1, 263

# Columns of data/interim/trips (validate writes them) plus the derived rider_fare.
INTERIM_COLUMNS = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "fare_amount",
    "tip_amount",
    "total_amount",
    "cbd_congestion_fee",
    "month",
]
EXPECTED_COLUMNS = INTERIM_COLUMNS + ["rider_fare"]
KEY_COLUMNS = INTERIM_COLUMNS[:10]


def add_rider_fare(df: pd.DataFrame) -> pd.DataFrame:
    """What the rider pays before tip, the quantity the fare model predicts."""
    return df.assign(rider_fare=df["total_amount"] - df["tip_amount"])


def sample_month(spark, interim_dir: Path, month: str, rows_available: int, n_rows: int):
    """About ``n_rows`` clean rows of one month, read back from data/interim, as pandas."""
    from pyspark.sql import functions as F

    trips = spark.read.parquet(str(interim_dir)).filter(F.col("month") == month)
    fraction = min(1.0, n_rows / rows_available) if rows_available else 1.0
    if fraction < 1.0:
        trips = trips.sample(withReplacement=False, fraction=fraction, seed=SAMPLE_SEED)
    with tempfile.TemporaryDirectory(prefix="farecast-ge-") as tmp:
        trips.write.mode("overwrite").parquet(tmp)
        pdf = pd.read_parquet(tmp)
    return add_rider_fare(pdf[INTERIM_COLUMNS])


def hard_expectations(rules: dict[str, Any]) -> list:
    """Expectations that clean data must always meet (a failure stops the pipeline)."""
    E = gx.expectations
    exps = [E.ExpectTableColumnsToMatchSet(column_set=EXPECTED_COLUMNS, exact_match=True)]
    exps += [E.ExpectColumnValuesToNotBeNull(column=c) for c in KEY_COLUMNS]
    exps += [
        E.ExpectColumnValuesToBeBetween(column=c, min_value=ZONE_MIN, max_value=ZONE_MAX)
        for c in ("PULocationID", "DOLocationID")
    ]
    exps += [
        E.ExpectColumnValuesToBeBetween(
            column="passenger_count",
            min_value=rules["min_passengers"],
            max_value=rules["max_passengers"],
        ),
        E.ExpectColumnValuesToBeBetween(
            column="trip_distance",
            min_value=0,
            max_value=rules["max_distance_miles"],
            strict_min=True,
        ),
        E.ExpectColumnValuesToBeBetween(
            column="rider_fare", min_value=rules["min_fare"], max_value=rules["max_fare"]
        ),
        E.ExpectColumnValuesToBeInSet(
            column="RatecodeID", value_set=list(rules["allowed_rate_codes"])
        ),
        E.ExpectColumnPairValuesAToBeGreaterThanB(
            column_A="tpep_dropoff_datetime", column_B="tpep_pickup_datetime", or_equal=False
        ),
    ]
    return exps


def soft_expectations(bounds: dict[str, list[float]]) -> list:
    """Typical-value expectations for a month (a failure is a warning only)."""
    E = gx.expectations
    lo_hi = {k: (float(v[0]), float(v[1])) for k, v in bounds.items()}
    return [
        E.ExpectColumnMeanToBeBetween(
            column="rider_fare",
            min_value=lo_hi["rider_fare_mean"][0],
            max_value=lo_hi["rider_fare_mean"][1],
        ),
        E.ExpectColumnMedianToBeBetween(
            column="trip_distance",
            min_value=lo_hi["trip_distance_median"][0],
            max_value=lo_hi["trip_distance_median"][1],
        ),
        E.ExpectColumnMeanToBeBetween(
            column="passenger_count",
            min_value=lo_hi["passenger_count_mean"][0],
            max_value=lo_hi["passenger_count_mean"][1],
        ),
    ]


def _plain(value: Any) -> Any:
    """Make GX result values (numpy numbers, timestamps) JSON-friendly."""
    return json.loads(
        json.dumps(value, default=lambda v: v.item() if hasattr(v, "item") else str(v))
    )


def summarize(result) -> dict[str, Any]:
    """Compact, JSON-friendly summary of one suite's validation result."""
    failed = []
    for r in result.results:
        if r.success:
            continue
        kwargs = r.expectation_config.kwargs
        details = {k: r.result.get(k) for k in ("observed_value", "unexpected_count")}
        failed.append(
            {
                "expectation": r.expectation_config.type,
                "column": kwargs.get("column")
                or f"{kwargs.get('column_A')} > {kwargs.get('column_B')}",
                **{k: _plain(v) for k, v in details.items() if v is not None},
            }
        )
    stats = result.statistics
    return {
        "success": bool(result.success),
        "evaluated": int(stats["evaluated_expectations"]),
        "passed": int(stats["successful_expectations"]),
        "failed": failed,
    }


def run_checkpoint(
    samples: dict[str, pd.DataFrame],
    rules: dict[str, Any],
    soft_bounds: dict[str, list[float]],
    docs_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Validate each month's sample with both suites and build Data Docs in ``docs_dir``.

    Returns ``{month: {"rows_checked", "hard": summary, "soft": summary}}``.
    """
    context = gx.get_context(mode="ephemeral")
    context.enable_analytics(False)
    context.variables.progress_bars = ProgressBarsConfig(globally=False)
    context.add_data_docs_site(
        DOCS_SITE,
        {
            "class_name": "SiteBuilder",
            "store_backend": {
                "class_name": "TupleFilesystemStoreBackend",
                "base_directory": str(Path(docs_dir).resolve()),
            },
            "site_index_builder": {"class_name": "DefaultSiteIndexBuilder"},
        },
    )
    suites = {
        HARD_SUITE: context.suites.add(gx.ExpectationSuite(name=HARD_SUITE)),
        SOFT_SUITE: context.suites.add(gx.ExpectationSuite(name=SOFT_SUITE)),
    }
    for exp in hard_expectations(rules):
        suites[HARD_SUITE].add_expectation(exp)
    for exp in soft_expectations(soft_bounds):
        suites[SOFT_SUITE].add_expectation(exp)

    source = context.data_sources.add_pandas("clean_trips")
    results: dict[str, dict[str, Any]] = {}
    for month, df in samples.items():
        tag = month.replace("-", "_")
        batch = source.add_dataframe_asset(f"trips_{tag}").add_batch_definition_whole_dataframe(
            "sample"
        )
        definitions = [
            context.validation_definitions.add(
                gx.ValidationDefinition(name=f"{suite}_{tag}", data=batch, suite=suites[suite])
            )
            for suite in (HARD_SUITE, SOFT_SUITE)
        ]
        checkpoint = context.checkpoints.add(
            gx.Checkpoint(
                name=f"validate_{tag}",
                validation_definitions=definitions,
                actions=[gx.checkpoint.UpdateDataDocsAction(name="update_data_docs")],
            )
        )
        outcome = checkpoint.run(batch_parameters={"dataframe": df})
        by_suite = {vr.suite_name: summarize(vr) for vr in outcome.run_results.values()}
        results[month] = {
            "rows_checked": len(df),
            "hard": by_suite[HARD_SUITE],
            "soft": by_suite[SOFT_SUITE],
        }
        for suite in (HARD_SUITE, SOFT_SUITE):
            s = results[month]["hard" if suite == HARD_SUITE else "soft"]
            if not s["success"]:
                log = logger.error if suite == HARD_SUITE else logger.warning
                log("%s: %s failed %s", month, suite, [f["expectation"] for f in s["failed"]])
        logger.info(
            "%s: expectations on %d rows: hard %d/%d, soft %d/%d passed",
            month,
            len(df),
            results[month]["hard"]["passed"],
            results[month]["hard"]["evaluated"],
            results[month]["soft"]["passed"],
            results[month]["soft"]["evaluated"],
        )
    return results
