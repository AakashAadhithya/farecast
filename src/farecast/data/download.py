"""DVC stage ``download``: fetch NYC TLC yellow taxi trip records.

Source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
One Parquet file per month, plus the taxi zone lookup table (zone ID -> borough, zone name).

The list of months comes from ``data.available_months`` in params.yaml, so adding a month
there and running ``dvc repro`` downloads only what is new.
"""

from __future__ import annotations

import time
from pathlib import Path

import requests

from farecast.config import load_params, require, resolve
from farecast.exceptions import DataDownloadError
from farecast.logging_utils import get_logger
from farecast.tracking import track_stage

BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
ZONE_LOOKUP_URL = f"{BASE_URL}/misc/taxi_zone_lookup.csv"
MAX_ATTEMPTS = 3

logger = get_logger("farecast.download")


def trip_file_name(month: str) -> str:
    """File name used by TLC for a month, e.g. 2024-01 -> yellow_tripdata_2024-01.parquet."""
    return f"yellow_tripdata_{month}.parquet"


def download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> int:
    """Stream ``url`` to ``dest`` and return the number of bytes written.

    The file is written to ``<dest>.part`` first and renamed at the end, so an interrupted
    download never leaves a truncated file behind. Failed attempts are retried with backoff.

    Raises:
        DataDownloadError: if every attempt fails.
    """
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Skipping %s (already present)", dest.name)
        return dest.stat().st_size

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            logger.info("Downloading %s (attempt %d/%d)", url, attempt, MAX_ATTEMPTS)
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        f.write(chunk)
            tmp.rename(dest)
            size = dest.stat().st_size
            logger.info("Saved %s (%.1f MB)", dest, size / 1e6)
            return size
        except (requests.RequestException, OSError) as exc:
            tmp.unlink(missing_ok=True)
            logger.warning("Download of %s failed: %s", url, exc)
            if attempt < MAX_ATTEMPTS:
                time.sleep(2**attempt)
    raise DataDownloadError(f"Could not download {url} after {MAX_ATTEMPTS} attempts")


def main() -> None:
    params = load_params()
    raw_dir = resolve(require(params, "data.raw_dir"))
    months = require(params, "data.available_months")

    with track_stage("download") as run:
        total_bytes = 0
        for month in months:
            name = trip_file_name(month)
            total_bytes += download_file(f"{BASE_URL}/trip-data/{name}", raw_dir / "trips" / name)
        total_bytes += download_file(ZONE_LOOKUP_URL, raw_dir / "taxi_zone_lookup.csv")
        run.extra["files"] = len(months) + 1
        run.extra["megabytes"] = round(total_bytes / 1e6, 1)


if __name__ == "__main__":
    main()
