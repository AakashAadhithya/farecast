"""DVC stage ``prepare_incoming``: sample the month being monitored for drift.

The month in ``data.incoming_month`` stands in for "new data arriving in production".
This stage samples it with Spark and writes data/processed/incoming.parquet, which the
drift stage compares against the training data.

It is a separate stage so that changing the incoming month re-runs only this stage and
the drift check, never the expensive training.
"""

from __future__ import annotations

from pyspark.sql import functions as F

from farecast.config import load_params, require, resolve
from farecast.exceptions import FeatureError
from farecast.features.build_features import sample_to_pandas, with_trip_columns
from farecast.logging_utils import get_logger
from farecast.spark_utils import get_spark
from farecast.tracking import track_stage

logger = get_logger("farecast.prepare_incoming")


def main() -> None:
    params = load_params()
    month = require(params, "data.incoming_month")
    if month not in require(params, "data.available_months"):
        raise FeatureError(f"incoming_month {month} is not listed in data.available_months")
    interim = resolve(require(params, "data.interim_dir")) / "trips"
    out_path = resolve(require(params, "data.processed_dir")) / "incoming.parquet"

    with track_stage("prepare_incoming") as run:
        spark = get_spark(require(params, "spark"))
        trips = with_trip_columns(spark.read.parquet(str(interim)).filter(F.col("month") == month))
        n = trips.count()
        if n == 0:
            raise FeatureError(f"No clean trips found for incoming month {month}")
        pdf = sample_to_pandas(
            trips, n, require(params, "sample.incoming_rows"), require(params, "sample.seed") + 100
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pdf.to_parquet(out_path, index=False)
        run.set_rows(rows_in=n, rows_out=len(pdf))
        logger.info("Incoming month %s: sampled %d of %d trips", month, len(pdf), n)
        spark.stop()


if __name__ == "__main__":
    main()
