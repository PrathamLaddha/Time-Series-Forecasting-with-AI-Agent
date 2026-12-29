"""The tables, for building queries. Migrations are what create them in MySQL."""

from sqlalchemy import (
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
