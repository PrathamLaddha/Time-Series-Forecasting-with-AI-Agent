"""The source files: what each one holds and where it goes.

A new file needs an entry here and a table. The checks and the loader work from this list.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy import Table

from inventory_agent.db import tables

MAX_INT = 2_147_483_647


@dataclass(frozen=True)
class Field:
    name: str  # in the file
    kind: str  # "date", "whole", "number", "text" or "flag"
    column: str = ""  # in the table, if it has another name
    max_length: int = 64
    may_be_empty: bool = False
    may_be_negative: bool = False


@dataclass(frozen=True)
class SourceFile:
    name: str
    table: Table
    fields: tuple[Field, ...]
    required: bool = False


DATE = Field("date", "date")
STORE = Field("store_nbr", "whole")
FAMILY = Field("family", "text")

# In loading order: stores come first, because other tables refer to them.
SOURCE_FILES = (
    SourceFile(
        "stores.csv",
        tables.stores,
        (STORE, *(Field(n, "text") for n in ("city", "state", "type")), Field("cluster", "whole")),
        required=True,
    ),
    SourceFile(
        "train.csv",
        tables.sales_daily,
        # Sales can be fractions, because some products are sold by weight.
        (DATE, STORE, FAMILY, Field("sales", "number"), Field("onpromotion", "whole")),
        required=True,
    ),
    SourceFile(
        "test.csv",
        tables.planned_promotions,
        (DATE, STORE, FAMILY, Field("onpromotion", "whole")),
    ),
    SourceFile(
        "transactions.csv", tables.store_transactions, (DATE, STORE, Field("transactions", "whole"))
    ),
    SourceFile(
        "holidays_events.csv",
        tables.holidays,
        (
            DATE,
            *(Field(n, "text") for n in ("type", "locale", "locale_name")),
            Field("description", "text", max_length=128),
            Field("transferred", "flag"),
        ),
    ),
    SourceFile(
        "oil.csv",
        tables.oil_prices,
        # There is no price on days when the market is closed. Prices can fall below zero.
        (
            DATE,
            Field("dcoilwtico", "number", "price", may_be_empty=True, may_be_negative=True),
        ),
    ),
)


def read(path: Path, source: SourceFile, chunk_rows: int = 500_000):
    """Yield the file in parts, as text, so that the checks see exactly what is in it."""
    names = [field.name for field in source.fields]
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
    if missing := [name for name in names if name not in header]:
        raise ValueError(f"{path.name} has no column named: {', '.join(missing)}")
    yield from pd.read_csv(
        path,
        usecols=names,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
        chunksize=chunk_rows,
    )
