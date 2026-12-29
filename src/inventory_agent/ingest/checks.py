"""Checks that every source goes through before it reaches the database."""

from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa

from inventory_agent.ingest.fmcg_csv import INTEGER_COLUMNS, TEXT_COLUMNS

KEY = ["date", "sku", "region", "channel", "pack_type"]
MAY_BE_NEGATIVE = ["units_sold", "stock_available", "delivered_qty"]
MAX_INT = 2_147_483_647


def _whole_number(low: int, high: int = MAX_INT) -> pa.Column:
    return pa.Column(float, [pa.Check.in_range(low, high), pa.Check(lambda s: s % 1 == 0)])


def _text(max_length: int) -> pa.Column:
    return pa.Column(object, pa.Check(lambda s: s.str.len().between(1, max_length)))


SCHEMA = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]"),
        **{name: _text(32) for name in ("sku", "region", "channel", "pack_type")},
        **{name: _text(64) for name in ("brand", "segment", "category")},
        "price_unit": pa.Column(float, pa.Check.in_range(0, 99_999_999)),
        "promotion_flag": pa.Column(float, pa.Check.isin([0, 1])),
        "delivery_days": _whole_number(0),
        **{name: _whole_number(-MAX_INT) for name in MAY_BE_NEGATIVE},
    }
)


@dataclass
class Checked:
    good: pd.DataFrame
    rejected: pd.DataFrame  # the source rows as they were, with a `reason` column
    negatives: dict[str, int]  # loaded as they are, but worth knowing about


def check(raw: pd.DataFrame) -> Checked:
    """Split source rows into good and rejected ones. Raises if two good rows share a key."""
    raw = raw.reset_index(drop=True)
    parsed = pd.DataFrame(index=raw.index)
    dates = pd.to_datetime(raw["date"], format="%Y-%m-%d", errors="coerce")
    parsed["date"] = dates.astype("datetime64[ns]")
    for column in TEXT_COLUMNS:
        parsed[column] = raw[column].str.strip().astype(object)
    for column in ["price_unit", *INTEGER_COLUMNS]:
        parsed[column] = pd.to_numeric(raw[column], errors="coerce").astype(float)

    reasons: dict[int, set[str]] = {}
    try:
        SCHEMA.validate(parsed, lazy=True)
    except pa.errors.SchemaErrors as error:
        failures = error.failure_cases
        if failures["index"].isna().any():
            raise  # a problem with the whole table, not with single rows
        for row, column in zip(failures["index"], failures["column"], strict=True):
            reasons.setdefault(int(row), set()).add(column)

    bad = parsed.index.isin(list(reasons))
    rejected = raw[bad].assign(
        reason=["bad " + ", ".join(sorted(reasons[i])) for i in raw.index[bad]]
    )
    good = parsed[~bad].copy()
    good[INTEGER_COLUMNS] = good[INTEGER_COLUMNS].astype(int)
    _refuse_duplicates(good)
    return Checked(
        good=good,
        rejected=rejected,
        negatives={c: int((good[c] < 0).sum()) for c in MAY_BE_NEGATIVE if (good[c] < 0).any()},
    )


def _refuse_duplicates(good: pd.DataFrame) -> None:
    # MySQL compares text without regard to case, so "Retail" and "retail" are the same key.
    keys = good[KEY].copy()
    for column in KEY[1:]:
        keys[column] = keys[column].str.casefold()
    repeated = keys.duplicated(keep=False)
    if repeated.any():
        example = good.loc[repeated, KEY].iloc[0]
        described = ", ".join(
            f"{name}={value:%Y-%m-%d}" if name == "date" else f"{name}={value}"
            for name, value in example.items()
        )
        raise ValueError(
            f"{int(repeated.sum())} rows share a date, sku, region, channel and pack type with "
            f"another row (for example {described}). Loading them would lose sales, so nothing "
            "was loaded."
        )
