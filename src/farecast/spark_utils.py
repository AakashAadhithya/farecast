"""Spark session factory used by the data engineering stages."""

from __future__ import annotations

from typing import Any

from pyspark.sql import SparkSession

from farecast.config import ensure_dir
from farecast.logging_utils import get_logger

logger = get_logger("farecast.spark")


def get_spark(spark_params: dict[str, Any]) -> SparkSession:
    """Create (or reuse) a local Spark session configured from params.yaml ``spark``.

    Settings:
        master: where Spark runs; ``local[*]`` uses every core of this machine.
        driver_memory: memory for the driver JVM (all work runs in it in local mode).
        shuffle_partitions: number of partitions after a shuffle (groupBy, join);
            the default of 200 is far too many for one machine.
        local_dir: scratch folder for shuffle and spill files (created if missing).
    """
    local_dir = ensure_dir(spark_params.get("local_dir", "data/spark_tmp"))
    spark = (
        SparkSession.builder.appName(spark_params.get("app_name", "farecast"))
        .master(spark_params.get("master", "local[*]"))
        .config("spark.driver.memory", spark_params.get("driver_memory", "4g"))
        .config("spark.sql.shuffle.partitions", str(spark_params.get("shuffle_partitions", 24)))
        .config("spark.local.dir", str(local_dir))
        .config("spark.sql.session.timeZone", "UTC")
        # Arrow-based toPandas breaks on some Java versions; large results are handed to
        # pandas through Parquet files instead (see build_features.sample_to_pandas).
        .config("spark.sql.execution.arrow.pyspark.enabled", "false")
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    logger.info(
        "Spark %s session ready (master=%s, driver_memory=%s, local_dir=%s)",
        spark.version,
        spark_params.get("master"),
        spark_params.get("driver_memory"),
        local_dir,
    )
    return spark
