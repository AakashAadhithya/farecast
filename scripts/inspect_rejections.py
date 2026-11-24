"""Read-only look at why raw TLC rows fail the ``null_required_field`` rule.

For each month it reports, on the raw file (nothing is written):
- how many rows have a null in at least one required column,
- which columns are null in those rows (per column and the most common combinations),
- the payment_type mix of rows with nulls versus complete rows.

Usage (from the project root):
    python scripts/inspect_rejections.py                 # 2024-01 and 2025-03
    python scripts/inspect_rejections.py 2024-06 2025-01
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from farecast.config import load_params, require, resolve
from farecast.data.download import trip_file_name
from farecast.data.validate import REQUIRED_SCHEMA

# payment_type codes from the TLC data dictionary
PAYMENT_TYPES = {
    0: "Flex Fare trip",
    1: "Credit card",
    2: "Cash",
    3: "No charge",
    4: "Dispute",
    5: "Unknown",
    6: "Voided trip",
}
EXTRA_COLUMNS = ["payment_type", "store_and_fwd_flag", "congestion_surcharge", "Airport_fee"]


def inspect_month(path: Path) -> None:
    present = set(pq.read_schema(path).names)
    required = list(REQUIRED_SCHEMA)
    columns = required + [c for c in EXTRA_COLUMNS if c in present]
    df = pd.read_parquet(path, columns=columns)
    has_null = df[required].isna().any(axis=1)
    n, n_null = len(df), int(has_null.sum())
    print(
        f"\n=== {path.name}: {n:,} rows, {n_null:,} with a null required field ({n_null / n:.1%})"
    )

    nulls = df.loc[has_null, columns].isna().sum()
    print("Null count per column, within those rows:")
    for col, count in nulls[nulls > 0].sort_values(ascending=False).items():
        tag = "required" if col in required else "other"
        print(f"  {col:<24} {count:>10,}  ({count / n_null:.1%})  [{tag}]")

    patterns = (
        df.loc[has_null, required]
        .isna()
        .apply(lambda r: ", ".join(c for c, v in r.items() if v), axis=1)
        .value_counts()
        .head(5)
    )
    print("Most common combinations of null required columns:")
    for combo, count in patterns.items():
        print(f"  {count:>10,}  ({count / n_null:.1%})  {combo}")

    print("payment_type: rows with a null required field vs complete rows")
    table = pd.DataFrame(
        {
            "null_rows": df.loc[has_null, "payment_type"].value_counts(dropna=False),
            "complete_rows": df.loc[~has_null, "payment_type"].value_counts(dropna=False),
        }
    ).fillna(0)
    table = table.astype(int).sort_index()
    for code, row in table.iterrows():
        label = PAYMENT_TYPES.get(int(code), "?") if pd.notna(code) else "missing"
        print(
            f"  {code!s:>4} {label:<15} null rows {row['null_rows']:>10,} "
            f"({row['null_rows'] / max(n_null, 1):6.1%})   complete rows {row['complete_rows']:>10,} "
            f"({row['complete_rows'] / max(n - n_null, 1):6.1%})"
        )
    flex = df["payment_type"] == 0
    if flex.any():
        print(
            f"payment_type 0: {int(flex.sum()):,} rows ({flex.mean():.1%} of the month); "
            f"{(flex & has_null).sum() / flex.sum():.1%} of them have a null required field; "
            f"they explain {(flex & has_null).sum() / max(n_null, 1):.1%} of all null rows"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("months", nargs="*", default=["2024-01", "2025-03"])
    args = parser.parse_args()
    raw_dir = resolve(require(load_params(), "data.raw_dir")) / "trips"
    for month in args.months:
        inspect_month(raw_dir / trip_file_name(month))


if __name__ == "__main__":
    main()
