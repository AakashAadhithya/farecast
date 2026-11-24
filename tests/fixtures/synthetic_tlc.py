"""Synthetic trip records in the exact NYC TLC yellow-taxi schema, for tests only.

The real pipeline always uses the real TLC data. Tests need something small, fast and
offline that still exercises every code path, so this module generates files with:

- the TLC column names and types (including type differences between years),
- realistic structure (fare grows with distance and time, rush hours are slower),
- deliberately bad rows (negative fares, zero distance, unknown zones, null fields),
- Flex Fare trips (payment_type 0, about 5% in 2024 and 15% in 2025) with null
  passenger_count, RatecodeID, store_and_fwd_flag, congestion_surcharge and Airport_fee,
  exactly as in the real files,
- a few exact duplicate records,
- a 2025 congestion fee on Manhattan trips, so drift detection has something to find.

Usage (from the project root):
    python tests/fixtures/synthetic_tlc.py --out data/raw --rows 50000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BOROUGH_BLOCKS = [  # (borough, first zone id, last zone id, pickup weight)
    ("EWR", 1, 1, 0.2),
    ("Queens", 2, 40, 0.6),
    ("Bronx", 41, 70, 0.3),
    ("Brooklyn", 71, 110, 0.6),
    ("Manhattan", 111, 230, 3.0),
    ("Staten Island", 231, 263, 0.1),
]
AIRPORTS = {1: "Newark Airport", 132: "JFK Airport", 138: "LaGuardia Airport"}
FLEX_FARE_SHARE = {"2024": 0.05, "2025": 0.15}  # payment_type 0 rows, as in the real data
DUPLICATE_SHARE = 0.002
FLEX_NULL_COLUMNS = [
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "congestion_surcharge",
    "Airport_fee",
]
CENTERS = {
    "EWR": (-14, 0),
    "Queens": (10, 3),
    "Bronx": (3, 12),
    "Brooklyn": (2, -8),
    "Manhattan": (0, 2),
    "Staten Island": (-8, -14),
}


def zone_table() -> pd.DataFrame:
    rows = []
    for borough, first, last, _ in BOROUGH_BLOCKS:
        for zid in range(first, last + 1):
            name = AIRPORTS.get(zid, f"{borough} Zone {zid}")
            b = "Queens" if zid in (132, 138) else borough
            rows.append(
                {"LocationID": zid, "Borough": b, "Zone": name, "service_zone": "Boro Zone"}
            )
    rows.append({"LocationID": 264, "Borough": "Unknown", "Zone": "N/A", "service_zone": "N/A"})
    rows.append(
        {"LocationID": 265, "Borough": "N/A", "Zone": "Outside of NYC", "service_zone": "N/A"}
    )
    df = pd.DataFrame(rows)
    df.loc[df["LocationID"] == 111, "Borough"] = "Manhattan"
    return df


def _zone_coordinates(zones: pd.DataFrame, rng: np.random.Generator) -> dict[int, np.ndarray]:
    coords = {}
    for zid, borough in zip(zones["LocationID"], zones["Borough"], strict=True):
        cx, cy = CENTERS.get(borough, (0, 0))
        coords[int(zid)] = np.array([cx, cy]) + rng.normal(0, 2.5, 2)
    coords[132], coords[138] = np.array([14.0, -4.0]), np.array([8.0, 6.0])
    return coords


def make_month(month: str, rows: int, zones: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Generate one month of synthetic trips in TLC column format."""
    rng = np.random.default_rng(seed + int(month.replace("-", "")))
    coords = _zone_coordinates(zones, np.random.default_rng(seed))
    valid = zones[zones["LocationID"] <= 263]
    weights = np.array(
        [
            next(w for _, first, last, w in BOROUGH_BLOCKS if first <= z <= last)
            for z in valid["LocationID"]
        ],
        dtype=float,
    )
    weights /= weights.sum()
    pu = rng.choice(valid["LocationID"].to_numpy(), rows, p=weights)
    do = rng.choice(valid["LocationID"].to_numpy(), rows, p=weights)

    start = pd.Timestamp(f"{month}-01")
    days = start.days_in_month
    pickup = start + pd.to_timedelta(rng.uniform(0, days * 86400, rows), unit="s")
    hour = pickup.hour.to_numpy()
    rush = np.isin(hour, [8, 9, 16, 17, 18])
    night = (hour < 6) | (hour >= 22)

    dist_straight = np.array(
        [np.linalg.norm(coords[a] - coords[b]) for a, b in zip(pu, do, strict=True)]
    )
    distance = np.round(
        dist_straight * rng.uniform(1.05, 1.35, rows) + rng.uniform(0.3, 1.2, rows), 2
    )
    speed = np.where(rush, 9.0, np.where(night, 19.0, 13.0)) * rng.uniform(0.8, 1.2, rows)
    duration_min = distance / speed * 60 + rng.uniform(1, 4, rows)
    dropoff = pickup + pd.to_timedelta(duration_min * 60, unit="s")

    fare = np.round(3.0 + 1.75 * distance + 0.35 * duration_min, 2)
    manhattan = set(zones.loc[zones["Borough"] == "Manhattan", "LocationID"])
    touches_manhattan = np.isin(pu, list(manhattan)) | np.isin(do, list(manhattan))
    congestion = np.where(touches_manhattan, 2.5, 0.0)
    airport_fee = np.where(np.isin(pu, [132, 138]), 1.75, 0.0)
    # Exaggerated (real fee: $0.75) so the small synthetic sample shows clear drift in tests.
    cbd_fee = np.where(touches_manhattan, 2.75, 0.0) if month >= "2025-01" else np.zeros(rows)
    extra = np.where(rush, 2.5, np.where(night, 1.0, 0.0))
    tip = np.round(np.where(rng.random(rows) < 0.7, fare * rng.uniform(0.1, 0.25, rows), 0.0), 2)
    total = np.round(fare + extra + 0.5 + 1.0 + congestion + airport_fee + cbd_fee + tip, 2)

    df = pd.DataFrame(
        {
            "VendorID": rng.choice([1, 2], rows).astype("int32"),
            "tpep_pickup_datetime": pickup.astype("datetime64[us]"),
            "tpep_dropoff_datetime": dropoff.astype("datetime64[us]"),
            "passenger_count": rng.choice([1, 1, 1, 1, 2, 2, 3, 4, 5, 6], rows).astype("float64"),
            "trip_distance": distance,
            "RatecodeID": rng.choice([1] * 97 + [2, 5, 99], rows).astype("float64"),
            "store_and_fwd_flag": "N",
            "PULocationID": pu.astype("int32"),
            "DOLocationID": do.astype("int32"),
            "payment_type": rng.choice([1, 2], rows).astype("int64"),
            "fare_amount": fare,
            "extra": extra,
            "mta_tax": 0.5,
            "tip_amount": tip,
            "tolls_amount": 0.0,
            "improvement_surcharge": 1.0,
            "total_amount": total,
            "congestion_surcharge": congestion,
            "Airport_fee": airport_fee,
        }
    )
    if month >= "2025-01":
        df["cbd_congestion_fee"] = cbd_fee
        # Type change between years; nullable Int64, because Flex Fare rows have no count.
        df["passenger_count"] = df["passenger_count"].astype("Int64")

    # Inject the kinds of bad rows found in the real files (about 4%).
    bad = rng.random(rows)
    df.loc[bad < 0.01, "fare_amount"] = -5.0
    df.loc[(bad >= 0.01) & (bad < 0.02), "trip_distance"] = 0.0
    df.loc[(bad >= 0.02) & (bad < 0.025), "PULocationID"] = 264
    df.loc[(bad >= 0.025) & (bad < 0.03), "tpep_dropoff_datetime"] = df["tpep_pickup_datetime"]
    df.loc[(bad >= 0.03) & (bad < 0.04), "passenger_count"] = np.nan

    # Flex Fare trips: payment_type 0 with the same columns null as in the real files.
    flex = (bad >= 0.04) & (rng.random(rows) < FLEX_FARE_SHARE[month[:4]] / 0.96)
    df.loc[flex, "payment_type"] = 0
    df["store_and_fwd_flag"] = df["store_and_fwd_flag"].astype(object)
    df.loc[flex, FLEX_NULL_COLUMNS] = None

    # A few exact duplicates of clean rows replace the last rows (the row count is unchanged).
    n_dup = max(1, int(rows * DUPLICATE_SHARE))
    clean_idx = np.flatnonzero((bad >= 0.04) & ~flex)
    sources = rng.choice(clean_idx[clean_idx < rows - n_dup], n_dup, replace=False)
    df = pd.concat([df.iloc[: rows - n_dup], df.iloc[sources]], ignore_index=True)
    return df


def write_dataset(out_dir: Path, months: list[str], rows: int, seed: int = 0) -> None:
    """Write zone lookup + one Parquet file per month into ``out_dir`` (TLC layout)."""
    out_dir = Path(out_dir)
    (out_dir / "trips").mkdir(parents=True, exist_ok=True)
    zones = zone_table()
    zones.to_csv(out_dir / "taxi_zone_lookup.csv", index=False)
    for month in months:
        make_month(month, rows, zones, seed).to_parquet(
            out_dir / "trips" / f"yellow_tripdata_{month}.parquet", index=False
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument(
        "--months",
        nargs="+",
        default=[
            "2024-01",
            "2024-02",
            "2024-03",
            "2024-04",
            "2024-05",
            "2024-06",
            "2025-01",
            "2025-02",
            "2025-03",
        ],
    )
    a = parser.parse_args()
    write_dataset(Path(a.out), a.months, a.rows)
    print(f"Wrote {len(a.months)} synthetic months of {a.rows} rows to {a.out}")
