"""Load the source files into MySQL. Rows are added or corrected; nothing is ever dropped."""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sqlalchemy import Connection, Engine, Table, select
from sqlalchemy.dialects.mysql import insert

from inventory_agent.db import tables
from inventory_agent.ingest.checks import check, refuse_duplicates
from inventory_agent.ingest.files import SOURCE_FILES, SourceFile, read

CHUNK_ROWS = 10_000


class TooManyRejected(Exception):
    pass


@dataclass
class LoadResult:
    file: str
    batch_id: int
    already_loaded: bool
    rows_loaded: int
    rows_rejected: int
    rejects_file: Path | None = None


def missing_files(folder: Path) -> tuple[list[str], list[str]]:
    """The required files, then the optional ones, that are not in the folder."""
    missing = [source for source in SOURCE_FILES if not (folder / source.name).is_file()]
    return [s.name for s in missing if s.required], [s.name for s in missing if not s.required]


def load_folder(
    engine: Engine, folder: Path, max_rejected_share: float = 0.02
) -> Iterator[LoadResult]:
    """Load each file that is there, in order. A file loads completely or not at all."""
    for source in SOURCE_FILES:
        if (folder / source.name).is_file():
            yield load_file(engine, folder / source.name, source, max_rejected_share)


def load_file(
    engine: Engine, path: Path, source: SourceFile, max_rejected_share: float = 0.02
) -> LoadResult:
    """Load one file. Loading the same file again changes nothing."""
    with path.open("rb") as file:
        file_hash = hashlib.file_digest(file, "sha256").hexdigest()
    batches = tables.ingest_batches
    with engine.connect() as connection:
        earlier = connection.execute(
            select(batches).where(batches.c.file_hash == file_hash, batches.c.source == source.name)
        ).one_or_none()
    if earlier:
        return LoadResult(
            source.name, earlier.batch_id, True, earlier.rows_loaded, earlier.rows_rejected
        )

    parts = [check(part, source) for part in read(path, source)]
    good = pd.concat([part[0] for part in parts], ignore_index=True)
    rejected = pd.concat([part[1] for part in parts])
    rows = len(good) + len(rejected)
    if not rows:
        raise ValueError(f"{source.name} has no rows")
    rejects_file = None
    if len(rejected):
        rejects_file = path.with_name(f"{path.stem}.rejected.csv")
        rejected.to_csv(rejects_file, index=False)
    if len(rejected) / rows > max_rejected_share:
        raise TooManyRejected(
            f"{source.name}: {len(rejected):,} of {rows:,} rows ({len(rejected) / rows:.1%}) "
            f"failed the checks, over the {max_rejected_share:.1%} limit. The file was not loaded. "
            f"See {rejects_file}."
        )
    refuse_duplicates(good, source)

    with engine.begin() as connection:
        batch_id = connection.execute(
            batches.insert().values(
                source=source.name,
                file_hash=file_hash,
                rows_loaded=len(good),
                rows_rejected=len(rejected),
            )
        ).inserted_primary_key[0]
        _upsert(connection, source.table, good)
    return LoadResult(source.name, batch_id, False, len(good), len(rejected), rejects_file)


def _upsert(connection: Connection, table: Table, frame: pd.DataFrame) -> None:
    columns = [column.name for column in table.columns]
    key = [column.name for column in table.primary_key]
    statement = insert(table)
    statement = statement.on_duplicate_key_update(
        {name: statement.inserted[name] for name in columns if name not in key}
    )
    # Writing in key order keeps InnoDB fast.
    frame = frame[columns].sort_values(key)
    for start in range(0, len(frame), CHUNK_ROWS):
        chunk = frame.iloc[start : start + CHUNK_ROWS].astype(object)
        connection.execute(statement, chunk.where(chunk.notna(), None).to_dict(orient="records"))
