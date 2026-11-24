"""Request -> model features transform, shared by training AND serving.

Why this module exists
----------------------
A classic production bug is training/serving skew: the features computed during training
differ slightly from the ones computed at prediction time. FareCast avoids it by building
model features in exactly one place. Training calls ``build_model_input`` on historical
trips; the MLflow pyfunc model calls the same function on live requests.

A request has only four fields known before the trip starts:

    pickup_zone_id, dropoff_zone_id, pickup_datetime, passenger_count

Everything else is derived from them plus lookup tables computed by Spark
(``FeatureArtifacts``): zone -> borough, and historical median distance, duration and fare
for each pickup/drop-off zone pair.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from farecast.exceptions import FeatureError

REQUEST_COLUMNS = ["pickup_zone_id", "dropoff_zone_id", "pickup_datetime", "passenger_count"]

BOROUGHS = ["Bronx", "Brooklyn", "EWR", "Manhattan", "Queens", "Staten Island", "Unknown"]
BOROUGH_CODES = {name: code for code, name in enumerate(BOROUGHS)}
UNKNOWN_BOROUGH = BOROUGH_CODES["Unknown"]

PAIR_STAT_COLUMNS = ["pair_median_distance", "pair_median_duration", "pair_median_fare"]

CATEGORICAL_FEATURES = ["pickup_zone_id", "dropoff_zone_id", "pu_borough", "do_borough"]
NUMERIC_FEATURES = [
    "pickup_hour",
    "pickup_dow",
    "is_weekend",
    "is_holiday",
    "passenger_count",
    "pu_is_airport",
    "do_is_airport",
    "same_zone",
    "pair_median_distance",
    "pair_median_duration",
    "pair_median_fare",
    "pair_log_count",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Groups used to turn per-feature contributions into plain-language explanations.
FEATURE_GROUPS = {
    "Route and distance": [
        "pickup_zone_id",
        "dropoff_zone_id",
        "pu_borough",
        "do_borough",
        "same_zone",
        "pair_median_distance",
        "pair_median_duration",
        "pair_median_fare",
        "pair_log_count",
    ],
    "Time of day": ["pickup_hour"],
    "Day of week or holiday": ["pickup_dow", "is_weekend", "is_holiday"],
    "Airport trip": ["pu_is_airport", "do_is_airport"],
    "Number of passengers": ["passenger_count"],
}


@dataclass
class FeatureArtifacts:
    """Lookup tables produced by the Spark ``featurize`` stage.

    Attributes:
        zones: one row per zone with columns LocationID, Borough, Zone.
        pair_stats: medians per (pickup_zone_id, dropoff_zone_id) with pair_count.
        borough_pair_stats: the same medians per (pu_borough, do_borough) name pair,
            used when a zone pair was rarely or never seen in training.
        meta: global medians, holiday dates, airport zone IDs and the training window.
    """

    zones: pd.DataFrame
    pair_stats: pd.DataFrame
    borough_pair_stats: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._zone_borough = dict(
            zip(self.zones["LocationID"].astype(int), self.zones["Borough"], strict=True)
        )
        self.holiday_dates = {pd.Timestamp(d).date() for d in self.meta.get("holidays", [])}
        self.airport_ids = set(int(z) for z in self.meta.get("airport_zone_ids", []))

    @classmethod
    def load(cls, directory: str | Path) -> FeatureArtifacts:
        """Read the artifacts written by ``save``."""
        d = Path(directory)
        try:
            with open(d / "meta.json") as f:
                meta = json.load(f)
            return cls(
                zones=pd.read_csv(d / "zones.csv"),
                pair_stats=pd.read_parquet(d / "pair_stats.parquet"),
                borough_pair_stats=pd.read_parquet(d / "borough_pair_stats.parquet"),
                meta=meta,
            )
        except (OSError, ValueError, KeyError) as exc:
            raise FeatureError(f"Cannot load feature artifacts from {d}: {exc}") from exc

    def save(self, directory: str | Path) -> None:
        """Write the artifacts as small files that are bundled into the model."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.zones.to_csv(d / "zones.csv", index=False)
        self.pair_stats.to_parquet(d / "pair_stats.parquet", index=False)
        self.borough_pair_stats.to_parquet(d / "borough_pair_stats.parquet", index=False)
        with open(d / "meta.json", "w") as f:
            json.dump(self.meta, f, indent=2, default=str)

    def borough_of(self, zone_ids: pd.Series) -> pd.Series:
        """Map zone IDs to borough names ("Unknown" for IDs not in the lookup)."""
        return zone_ids.map(self._zone_borough).fillna("Unknown")

    def is_known_zone(self, zone_id: int) -> bool:
        return int(zone_id) in self._zone_borough


def validate_request_frame(df: pd.DataFrame) -> None:
    """Raise FeatureError if required request columns are missing or empty."""
    missing = [c for c in REQUEST_COLUMNS if c not in df.columns]
    if missing:
        raise FeatureError(f"Request is missing columns: {missing}")
    if df[REQUEST_COLUMNS].isna().any().any():
        raise FeatureError("Request contains empty values")


def build_model_input(requests: pd.DataFrame, artifacts: FeatureArtifacts) -> pd.DataFrame:
    """Turn raw trip requests into the model feature matrix (columns = ``FEATURES``).

    Args:
        requests: DataFrame with ``REQUEST_COLUMNS``; pickup_datetime may be a string
            (ISO 8601) or a timestamp.
        artifacts: lookup tables from the featurize stage.

    Returns:
        A new DataFrame with one row per request, in the same order.
    """
    validate_request_frame(requests)
    out = pd.DataFrame(index=requests.index)
    pu = requests["pickup_zone_id"].astype(int)
    do = requests["dropoff_zone_id"].astype(int)
    try:
        ts = pd.to_datetime(requests["pickup_datetime"])
    except (ValueError, TypeError) as exc:
        raise FeatureError(f"Invalid pickup_datetime: {exc}") from exc
    if getattr(ts.dt, "tz", None) is not None:
        # Requests are in New York local time; drop the offset after converting to it.
        ts = ts.dt.tz_convert("America/New_York").dt.tz_localize(None)

    out["pickup_zone_id"] = pu
    out["dropoff_zone_id"] = do
    pu_borough_name = artifacts.borough_of(pu)
    do_borough_name = artifacts.borough_of(do)
    out["pu_borough"] = pu_borough_name.map(BOROUGH_CODES).fillna(UNKNOWN_BOROUGH).astype(int)
    out["do_borough"] = do_borough_name.map(BOROUGH_CODES).fillna(UNKNOWN_BOROUGH).astype(int)

    out["pickup_hour"] = ts.dt.hour.astype(int)
    out["pickup_dow"] = ts.dt.dayofweek.astype(int)  # Monday = 0
    out["is_weekend"] = (out["pickup_dow"] >= 5).astype(int)
    out["is_holiday"] = ts.dt.date.isin(artifacts.holiday_dates).astype(int)
    out["passenger_count"] = requests["passenger_count"].astype(int)
    out["pu_is_airport"] = pu.isin(artifacts.airport_ids).astype(int)
    out["do_is_airport"] = do.isin(artifacts.airport_ids).astype(int)
    out["same_zone"] = (pu == do).astype(int)

    # Zone-pair history, falling back to borough-pair history, then to global medians.
    keys = pd.DataFrame({"pickup_zone_id": pu.values, "dropoff_zone_id": do.values})
    pair = keys.merge(artifacts.pair_stats, on=["pickup_zone_id", "dropoff_zone_id"], how="left")
    boro_keys = pd.DataFrame(
        {"pu_borough": pu_borough_name.values, "do_borough": do_borough_name.values}
    )
    boro = boro_keys.merge(
        artifacts.borough_pair_stats, on=["pu_borough", "do_borough"], how="left"
    )
    global_medians = artifacts.meta.get("global_medians", {})
    for col in PAIR_STAT_COLUMNS:
        values = pair[col].fillna(boro[col]).fillna(global_medians.get(col, 0.0))
        out[col] = values.to_numpy(dtype=float)
    out["pair_log_count"] = np.log1p(pair["pair_count"].fillna(0).to_numpy(dtype=float))

    return out[FEATURES]


def group_contributions(contribs: pd.DataFrame) -> pd.DataFrame:
    """Sum per-feature contributions into the plain-language groups of FEATURE_GROUPS."""
    return pd.DataFrame(
        {group: contribs[cols].sum(axis=1) for group, cols in FEATURE_GROUPS.items()},
        index=contribs.index,
    )
