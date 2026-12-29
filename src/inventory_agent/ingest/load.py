"""Load a sales file into MySQL. Rows are added or corrected; nothing is ever dropped."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, Engine, Table, select
from sqlalchemy.dialects.mysql import insert

from inventory_agent.db import tables
from inventory_agent.ingest import fmcg_csv
from inventory_agent.ingest.checks import KEY, check

CHUNK_ROWS = 5_000


class TooManyRejected(Exception):
    pass


@dataclass
class LoadResult:
    batch_id: int
    already_loaded: bool
    rows_loaded: int
    rows_rejected: int
    rejects_file: Path | None = None
    negatives: dict[str, int] = field(default_factory=dict)


def load_file(engine: Engine, path: Path, max_rejected_share: float = 0.02) -> LoadResult:
    """Load one file, all or nothing. Loading the same file again changes nothing."""
    with path.open("rb") as file:
        file_hash = hashlib.file_digest(file, "sha256").hexdigest()
    batches = tables.ingest_batches
    with engine.connect() as connection:
        earlier = connection.execute(
            select(batches).where(batches.c.file_hash == file_hash)
        ).one_or_none()
    if earlier:
        return LoadResult(earlier.batch_id, True, earlier.rows_loaded, earlier.rows_rejected)

    raw = fmcg_csv.read(path)
    if raw.empty:
        raise ValueError(f"{path.name} has no rows")
    checked = check(raw)
    rejects_file = None
    if len(checked.rejected):
        rejects_file = path.with_name(f"{path.stem}.rejected.csv")
        checked.rejected.to_csv(rejects_file, index=False)
    share = len(checked.rejected) / len(raw)
    if share > max_rejected_share:
        raise TooManyRejected(
            f"{len(checked.rejected)} of {len(raw)} rows ({share:.1%}) failed the checks, over the "
            f"{max_rejected_share:.1%} limit. Nothing was loaded. See {rejects_file}."
        )

    good = checked.good
    # If a product's details differ between rows, the latest day wins.
    products = good.sort_values("date").drop_duplicates("sku", keep="last")
    with engine.begin() as connection:
        batch_id = connection.execute(
            batches.insert().values(
                source=path.name,
                file_hash=file_hash,
                rows_loaded=len(good),
                rows_rejected=len(checked.rejected),
            )
        ).inserted_primary_key[0]
        _upsert(connection, tables.products, products)
        rows = good.assign(batch_id=batch_id)
        for table in (tables.sales_daily, tables.stock_daily, tables.deliveries):
            _upsert(connection, table, rows)
    return LoadResult(
        batch_id, False, len(good), len(checked.rejected), rejects_file, checked.negatives
    )


def _upsert(connection: Connection, table: Table, frame: pd.DataFrame) -> None:
    columns = [column.name for column in table.columns]
    key = {column.name for column in table.primary_key}
    statement = insert(table)
    statement = statement.on_duplicate_key_update(
        {name: statement.inserted[name] for name in columns if name not in key}
    )
    for chunk in _chunks(frame[columns]):
        connection.execute(statement, chunk.to_dict(orient="records"))


def _chunks(frame: pd.DataFrame) -> Iterator[pd.DataFrame]:
    if "date" in frame:
        # Writing in key order keeps InnoDB fast.
        frame = frame.sort_values(KEY).assign(date=lambda f: f["date"].dt.date)
    for start in range(0, len(frame), CHUNK_ROWS):
        yield frame.iloc[start : start + CHUNK_ROWS]
