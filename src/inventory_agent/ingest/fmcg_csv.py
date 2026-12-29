"""Adapter for the FMCG sales CSV.

A new source gets its own adapter that returns these same columns; nothing after it changes.
"""

from pathlib import Path

import pandas as pd

TEXT_COLUMNS = ["sku", "brand", "segment", "category", "channel", "region", "pack_type"]
INTEGER_COLUMNS = [
    "promotion_flag",
    "delivery_days",
    "stock_available",
    "delivered_qty",
    "units_sold",
]
COLUMNS = ["date", *TEXT_COLUMNS, "price_unit", *INTEGER_COLUMNS]


def read(path: Path) -> pd.DataFrame:
    """Read the file as text, so that the checks see exactly what is in it."""
    raw = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"{path.name} has no column named: {', '.join(missing)}")
    return raw[COLUMNS]
