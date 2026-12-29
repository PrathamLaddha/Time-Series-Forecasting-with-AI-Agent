"""The tables, for building queries. Migrations are what create them in MySQL."""

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    func,
)

metadata = MetaData()

ingest_batches = Table(
    "ingest_batches",
    metadata,
    Column("batch_id", Integer, primary_key=True, autoincrement=True),
    Column("source", String(255), nullable=False),
    Column("file_hash", String(64), nullable=False, unique=True),
    Column("rows_loaded", Integer, nullable=False),
    Column("rows_rejected", Integer, nullable=False),
    Column("loaded_at", DateTime, nullable=False, server_default=func.now()),
)

products = Table(
    "products",
    metadata,
    Column("sku", String(32), primary_key=True),
    Column("brand", String(64), nullable=False),
    Column("segment", String(64), nullable=False),
    Column("category", String(64), nullable=False),
)


def _source_key() -> list[Column]:
    """One row of the source file: a product, on a day, in one region, channel and pack."""
    return [
        Column("date", Date, primary_key=True),
        Column("sku", ForeignKey("products.sku"), primary_key=True),
        Column("region", String(32), primary_key=True),
        Column("channel", String(32), primary_key=True),
        Column("pack_type", String(32), primary_key=True),
    ]


def _batch() -> Column:
    return Column("batch_id", ForeignKey("ingest_batches.batch_id"), nullable=False)


sales_daily = Table(
    "sales_daily",
    metadata,
    *_source_key(),
    Column("units_sold", Integer, nullable=False),
    Column("price_unit", Numeric(10, 2), nullable=False),
    Column("promotion_flag", Boolean, nullable=False),
    _batch(),
)

stock_daily = Table(
    "stock_daily",
    metadata,
    *_source_key(),
    Column("stock_available", Integer, nullable=False),
    _batch(),
)

deliveries = Table(
    "deliveries",
    metadata,
    *_source_key(),
    Column("delivered_qty", Integer, nullable=False),
    # Kept as it is in the file. Whether it is the supplier lead time is not confirmed yet.
    Column("delivery_days", Integer, nullable=False),
    _batch(),
)
