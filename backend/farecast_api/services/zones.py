"""Taxi zone names, loaded from the TLC zone lookup that the pipeline downloads."""

from __future__ import annotations

import csv
from pathlib import Path

from farecast_api.errors import DataNotReadyError, InvalidInputError

EXCLUDED_ZONES = {264, 265}  # "Unknown" and "Outside of NYC"


class ZoneService:
    """Zone ID -> (name, borough). Reloads lazily if the file appears later."""

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = csv_path
        self._zones: dict[int, dict] = {}

    def _load(self) -> None:
        if not self.csv_path.exists():
            raise DataNotReadyError(
                "Zone list is not available yet",
                f"{self.csv_path} not found; run the data pipeline first",
            )
        zones = {}
        with open(self.csv_path, newline="") as f:
            for row in csv.DictReader(f):
                zid = int(row["LocationID"])
                if zid in EXCLUDED_ZONES:
                    continue
                zones[zid] = {
                    "id": zid,
                    "name": row.get("Zone") or "Unknown",
                    "borough": row.get("Borough") or "Unknown",
                }
        self._zones = zones

    def all(self) -> list[dict]:
        if not self._zones:
            self._load()
        return sorted(self._zones.values(), key=lambda z: (z["borough"], z["name"]))

    def get(self, zone_id: int) -> dict:
        if not self._zones:
            self._load()
        zone = self._zones.get(zone_id)
        if zone is None:
            raise InvalidInputError(f"Unknown taxi zone {zone_id}")
        return zone
