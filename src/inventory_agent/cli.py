"""The `inventory-agent` command."""

import argparse
import sys
from pathlib import Path

from alembic.util.exc import CommandError
from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError, OperationalError, ProgrammingError

from inventory_agent.config import get_settings
from inventory_agent.db import make_engine, upgrade
from inventory_agent.ingest.load import LoadResult, TooManyRejected, load_folder, missing_files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inventory-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database tables")
    load = commands.add_parser("load", help="update the tables, then load the source files")
    load.add_argument("folder", type=Path, nargs="?", help="default: INVENTORY_DATA_DIR")
    serve = commands.add_parser("serve", help="start the API")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    try:
        settings = get_settings()
    except ValidationError as error:
        names = ", ".join(f"INVENTORY_{e['loc'][0]}".upper() for e in error.errors())
        return _fail(f"Missing or invalid settings: {names}. See .env.example.")

    if args.command == "serve":
        import uvicorn

        uvicorn.run("inventory_agent.api.app:app", host="127.0.0.1", port=args.port)
        return 0

    try:
        engine = make_engine(settings)
        if args.command == "load":
            return _load(engine, args.folder or settings.data_dir, settings.max_rejected_share)
        upgrade(engine)
        print("The database is up to date.")
        return 0
    except CommandError:
        return _fail(
            f"The database {settings.db_name} was made by an earlier version of this project. "
            "Create a new one and put its name in INVENTORY_DB_NAME."
        )
    except (OperationalError, ProgrammingError) as error:
        return _fail(f"MySQL refused the request: {error.orig}")


def _load(engine, folder: Path, max_rejected_share: float) -> int:
    required, optional = missing_files(folder)
    if required:
        return _fail(f"Not found in {folder}: {', '.join(required)}. Nothing was loaded.")
    upgrade(engine)
    print("Loading. The first load of train.csv takes a few minutes.", flush=True)
    try:
        for result in load_folder(engine, folder, max_rejected_share):
            _report(result)
    except (TooManyRejected, ValueError) as error:
        return _fail(str(error))
    except IntegrityError as error:
        return _fail(f"A row refers to a store that is not in stores.csv: {error.orig}")
    if optional:
        print(f"Skipped, not in {folder}: {', '.join(optional)}")
    return 0


def _report(result: LoadResult) -> None:
    if result.already_loaded:
        print(f"{result.file}: already loaded, nothing changed")
        return
    print(f"{result.file}: loaded {result.rows_loaded:,} rows", flush=True)
    if result.rows_rejected:
        print(f"  set aside {result.rows_rejected:,} bad rows in {result.rejects_file}")


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
