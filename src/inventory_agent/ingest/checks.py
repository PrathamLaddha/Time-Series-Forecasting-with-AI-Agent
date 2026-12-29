"""Checks that every row goes through before it reaches the database."""

import numpy as np
import pandas as pd

from inventory_agent.ingest.files import MAX_INT, Field, SourceFile


def check(raw: pd.DataFrame, source: SourceFile) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows of text into good ones, ready for the table, and rejected ones with a reason."""
    good = pd.DataFrame(index=raw.index)
    reasons = pd.Series("", index=raw.index)
    for field in source.fields:
        values, bad = _parse(raw[field.name].str.strip(), field)
        good[field.column or field.name] = values
        reasons = reasons.mask(bad, reasons + ", " + field.name)
    rejected = reasons != ""
    good = good[~rejected].copy()
    for field in source.fields:
        if field.kind == "whole":
            good[field.name] = good[field.name].astype("int64")
        elif field.kind == "flag":
            good[field.name] = good[field.name].astype(bool)
    return good, raw[rejected].assign(reason="bad " + reasons[rejected].str[2:])


def _parse(text: pd.Series, field: Field) -> tuple[pd.Series, pd.Series]:
    """The values, and which of them break the field's rules."""
    if field.kind == "date":
        values = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
        return values, values.isna()
    if field.kind == "text":
        # Few distinct values are repeated many times, so categories save a lot of memory.
        return text.astype("category"), ~text.str.len().between(1, field.max_length)
    if field.kind == "flag":
        values = text.str.casefold().map({"true": True, "false": False})
        return values, values.isna()
    values = pd.to_numeric(text, errors="coerce").replace([np.inf, -np.inf], np.nan)
    bad = values.isna() & ~(field.may_be_empty & (text == ""))
    if not field.may_be_negative:
        bad |= values < 0
    if field.kind == "whole":
        bad |= (values % 1 != 0) | (values > MAX_INT)
    return values, bad


def refuse_duplicates(good: pd.DataFrame, source: SourceFile) -> None:
    """Raise if two rows share a key, because keeping one would lose the other's figures."""
    key = [column.name for column in source.table.primary_key]
    compared = good[key].copy()
    for name in key:
        if isinstance(compared[name].dtype, pd.CategoricalDtype) or compared[name].dtype == object:
            # MySQL compares text without regard to case, so "Dairy" and "DAIRY" are the same key.
            compared[name] = compared[name].astype(str).str.casefold().astype("category")
    repeated = compared.duplicated(keep=False)
    if repeated.any():
        first = good.loc[repeated, key].iloc[0]
        described = ", ".join(
            f"{name}={value:%Y-%m-%d}" if name == "date" else f"{name}={value}"
            for name, value in first.items()
        )
        raise ValueError(
            f"{source.name}: {int(repeated.sum())} rows share a {', '.join(key)} with another row "
            f"(for example {described}). The file was not loaded."
        )
