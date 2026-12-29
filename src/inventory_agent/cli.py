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
    commands.add_parser("train", help="test the forecast on past periods, then save a new model")
    forecast = commands.add_parser("forecast", help="forecast sales now, with the latest model")
    forecast.add_argument("--days", type=int, required=True, help="how many days ahead, up to 92")
    forecast.add_argument("--sku", action="append", help="one product; repeat for more")
    forecast.add_argument("--csv", type=Path, help="also write every day to this file")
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
        if args.command == "train":
            return _train(engine, settings.models_dir)
        if args.command == "forecast":
            return _forecast(engine, settings.models_dir, args.days, args.sku, args.csv)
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


def _train(engine, models_dir: Path) -> int:
    # Imported here so that the other commands work without LightGBM's system library.
    from inventory_agent.forecast import backtest, model
    from inventory_agent.forecast.history import read_history

    try:
        history, categories = read_history(engine)
        print("Testing on past periods. This takes under a minute.")
        errors = backtest.summarise(backtest.run(history, categories))
        print(backtest.describe(errors))
        if not backtest.beats_last_week(errors):
            return _fail('The model does not beat "same as last week", so it was not saved.')
        path = model.save(model.train(history, categories), history, errors, models_dir)
    except ValueError as error:
        return _fail(str(error))
    print(f"Saved the model, trained on sales up to {history.index[-1]:%Y-%m-%d}, in {path}.")
    return 0


def _forecast(engine, models_dir: Path, days: int, skus: list[str] | None, csv: Path | None) -> int:
    from inventory_agent.forecast import model
    from inventory_agent.forecast.history import read_history

    try:
        trained, info = model.load_latest(models_dir)
        history, categories = read_history(engine)
        result = model.forecast(trained, history, categories, days, skus)
    except ValueError as error:
        return _fail(str(error))
    first, last = result["date"].min(), result["date"].max()
    print(f"Units from {first:%Y-%m-%d} to {last:%Y-%m-%d}, with model {info.model_id}.")
    print(f"Sales data runs to {history.index[-1]:%Y-%m-%d}.")
    for sku, units in result.groupby("sku")["units"].sum().items():
        print(f"{sku}  {units:>8,.0f}")
    left_out = sorted(set(skus or history.columns) - set(result["sku"]))
    if left_out:
        print(f"Left out, not enough recent sales: {', '.join(left_out)}")
    if csv:
        result.assign(units=result["units"].round(1)).to_csv(csv, index=False)
        print(f"Wrote every day to {csv}.")
    return 0


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
