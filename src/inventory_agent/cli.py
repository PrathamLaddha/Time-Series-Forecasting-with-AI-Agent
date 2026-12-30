"""The `inventory-agent` command."""

import argparse
import re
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
    commands.add_parser("train", help="test the forecast on past periods, then save a new model")
    forecast = commands.add_parser("forecast", help="forecast sales now, with the latest model")
    forecast.add_argument("--days", type=int, required=True, help="how many days ahead, up to 92")
    forecast.add_argument("--store", type=int, help="one store number")
    forecast.add_argument("--family", help='one product family, such as "DAIRY"')
    forecast.add_argument("--csv", type=Path, help="also write every day to this file")
    ask = commands.add_parser("ask", help="ask a question in plain language")
    ask.add_argument("question", nargs="?", help="leave out to ask several, one after another")
    ask.add_argument("--steps", action="store_true", help="also show which tools were used")
    commands.add_parser("setup", help="add your Gemini API key and the read-only MySQL login")
    commands.add_parser("mcp", help="offer the tools to another MCP app, over stdin and stdout")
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

    if args.command == "mcp":
        from inventory_agent.tools.server import server_from_settings

        server_from_settings(settings).run()
        return 0

    try:
        engine = make_engine(settings)
        if args.command == "setup":
            from inventory_agent.setup import run

            return run(engine, settings)
        if args.command == "ask":
            return _ask(engine, settings, args)
        if args.command == "load":
            return _load(engine, args.folder or settings.data_dir, settings.max_rejected_share)
        if args.command == "train":
            return _train(engine, settings.models_dir)
        if args.command == "forecast":
            return _forecast(engine, settings.models_dir, args)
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


def _train(engine, models_dir: Path) -> int:
    # Imported here so that the other commands work without LightGBM's system library.
    from inventory_agent.forecast import backtest, model
    from inventory_agent.forecast.data import read_data

    try:
        print("Reading the sales.", flush=True)
        data = read_data(engine)
        print("Testing on six past periods. This takes a few minutes.", flush=True)
        errors = backtest.run(data)
        print(backtest.describe(errors))
        if not backtest.beats_last_week(errors):
            return _fail('The model does not beat "same as last week", so it was not saved.')
        path = model.save(model.train(data), data, errors, models_dir)
    except ValueError as error:
        return _fail(str(error))
    print(f"Saved the model, trained on sales up to {data.sales.index[-1]:%Y-%m-%d}, in {path}.")
    return 0


def _forecast(engine, models_dir: Path, args: argparse.Namespace) -> int:
    from inventory_agent.forecast import model
    from inventory_agent.forecast.data import read_data
    from inventory_agent.forecast.features import DAYS_NEEDED

    try:
        trained, info = model.load_latest(models_dir)
        data = read_data(engine, DAYS_NEEDED)
        result = model.forecast(trained, data, args.days, args.store, args.family)
    except ValueError as error:
        return _fail(str(error))
    first, last = result["date"].min(), result["date"].max()
    print(f"Sales from {first:%Y-%m-%d} to {last:%Y-%m-%d}, with model {info.model_id}.")
    print(f"Sales data runs to {data.sales.index[-1]:%Y-%m-%d}.")
    # One family: compare stores. Otherwise: compare families.
    by = "store_nbr" if args.family and args.store is None else "family"
    totals = result.groupby(by)["sales"].sum().sort_values(ascending=False)
    for name, sales in totals.items():
        print(f"{name:<28}{sales:>14,.0f}")
    print(f"{'Total':<28}{totals.sum():>14,.0f}")
    if args.csv:
        result.assign(sales=result["sales"].round(2)).to_csv(args.csv, index=False)
        print(f"Wrote every day to {args.csv}.")
    return 0


def _ask(engine, settings, args: argparse.Namespace) -> int:
    import asyncio
    import logging

    from inventory_agent.query import build_facade
    from inventory_agent.query.clients.base import LLMError

    try:
        facade = build_facade(engine, settings)
    except LLMError as error:
        return _fail(str(error))

    # A tool that refuses a request is part of normal work here: the AI corrects the call.
    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    # The answer already says when the database failed, without a page of details.
    logging.getLogger("inventory_agent").setLevel(logging.CRITICAL)

    async def answer(question: str, conversation: list) -> bool:
        result = await facade.run(question, conversation)
        if args.steps:
            for use in result.tool_calls:
                print(f"  [{use.tool}{' failed' if use.failed else ''}] {use.arguments}")
            print(f"  {result.seconds} seconds, {result.tokens:,} tokens, {result.model}")
        # Bold marks are for web pages. In a terminal they are only clutter.
        plain = re.sub(r"\*\*(.+?)\*\*", r"\1", result.text)
        print(plain, file=sys.stderr if result.status == "failed" else sys.stdout)
        return result.status != "failed"

    async def chat() -> None:
        print("Ask about sales or forecasts. Press Enter on an empty line to stop.")
        conversation = []
        while question := input("\n> ").strip():
            await answer(question, conversation)

    if args.question:
        return 0 if asyncio.run(answer(args.question, [])) else 1
    try:
        asyncio.run(chat())
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
