"""The tables, for building queries. Migrations are what create them in MySQL."""

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)

metadata = MetaData()

ingest_batches = Table(
    "ingest_batches",
    metadata,
    Column("batch_id", Integer, primary_key=True, autoincrement=True),
    Column("source", String(255), nullable=False),
    Column("file_hash", String(64), nullable=False),
    Column("rows_loaded", Integer, nullable=False),
    Column("rows_rejected", Integer, nullable=False),
    Column("loaded_at", DateTime, nullable=False, server_default=func.now()),
    UniqueConstraint("source", "file_hash"),
)

stores = Table(
    "stores",
    metadata,
    Column("store_nbr", Integer, primary_key=True, autoincrement=False),
    Column("city", String(64), nullable=False),
    Column("state", String(64), nullable=False),
    Column("type", String(64), nullable=False),
    Column("cluster", Integer, nullable=False),
)


def _date() -> Column:
    return Column("date", Date, primary_key=True)


def _store() -> Column:
    return Column("store_nbr", ForeignKey("stores.store_nbr"), primary_key=True)


def _family() -> Column:
    return Column("family", String(64), primary_key=True)


# One product family, in one store, on one day.
sales_daily = Table(
    "sales_daily",
    metadata,
    _store(),
    _family(),
    _date(),
    Column("sales", Double, nullable=False),
    # How many of the family's items were on promotion.
    Column("onpromotion", Integer, nullable=False),
)

# Promotions already known for days that have no sales yet.
planned_promotions = Table(
    "planned_promotions",
    metadata,
    _store(),
    _family(),
    _date(),
    Column("onpromotion", Integer, nullable=False),
)

store_transactions = Table(
    "store_transactions",
    metadata,
    _store(),
    _date(),
    Column("transactions", Integer, nullable=False),
)

holidays = Table(
    "holidays",
    metadata,
    _date(),
    Column("locale_name", String(64), primary_key=True),
    Column("description", String(128), primary_key=True),
    Column("type", String(64), nullable=False),
    # National, Regional or Local. locale_name is the country, state or city it applies to.
    Column("locale", String(64), nullable=False),
    # True if the day off was moved to another date, so this one was a normal working day.
    Column("transferred", Boolean, nullable=False),
)

oil_prices = Table("oil_prices", metadata, _date(), Column("price", Double))

# One forecast that someone asked for. Its daily figures are in forecast_values.
forecast_runs = Table(
    "forecast_runs",
    metadata,
    Column("run_id", Integer, primary_key=True, autoincrement=True),
    Column("model_id", String(64), nullable=False),
    Column("made_at", DateTime, nullable=False, server_default=func.now()),
    Column("sales_known_up_to", Date, nullable=False),
    Column("first_day", Date, nullable=False),
    Column("last_day", Date, nullable=False),
)

forecast_values = Table(
    "forecast_values",
    metadata,
    Column("run_id", ForeignKey("forecast_runs.run_id"), primary_key=True),
    _store(),
    _family(),
    _date(),
    Column("sales", Double, nullable=False),
)

# Every question asked in plain language, to see which ones go wrong.
question_log = Table(
    "question_log",
    metadata,
    Column("question_id", Integer, primary_key=True, autoincrement=True),
    Column("asked_at", DateTime, nullable=False, server_default=func.now()),
    Column("question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    # answered, stopped (too many tool calls) or failed.
    Column("status", String(16), nullable=False),
    Column("model", String(64), nullable=False),
    Column("tool_calls", JSON, nullable=False),
    Column("tokens", Integer, nullable=False),
    Column("seconds", Double, nullable=False),
)
