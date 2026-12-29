"""The `inventory-agent` command."""

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy.exc import OperationalError, ProgrammingError

from inventory_agent.config import get_settings
from inventory_agent.db import make_engine, upgrade
from inventory_agent.ingest.load import TooManyRejected, load_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inventory-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or update the database tables")
    load = commands.add_parser("load", help="update the tables, then load a sales file")
    load.add_argument("file", type=Path, nargs="?", help="default: INVENTORY_SALES_FILE")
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
            path = args.file or settings.sales_file
            if not path.is_file():
                return _fail(f"No sales file at {path}. Set INVENTORY_SALES_FILE or pass a path.")
            upgrade(engine)
            return _load(engine, path, settings.max_rejected_share)
        upgrade(engine)
        print("The database is up to date.")
        return 0
    except (OperationalError, ProgrammingError) as error:
        return _fail(f"MySQL refused the request: {error.orig}")


def _load(engine, path: Path, max_rejected_share: float) -> int:
    try:
        result = load_file(engine, path, max_rejected_share)
    except (TooManyRejected, ValueError) as error:
        return _fail(str(error))
    if result.already_loaded:
        print(f"{path.name} was already loaded as batch {result.batch_id}. Nothing changed.")
        return 0
    print(f"Loaded {result.rows_loaded:,} rows from {path.name} as batch {result.batch_id}.")
    if result.rows_rejected:
        print(f"Set aside {result.rows_rejected:,} bad rows in {result.rejects_file}.")
    for column, count in result.negatives.items():
        print(f"Note: {count:,} loaded rows have a negative {column}.")
    return 0


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
