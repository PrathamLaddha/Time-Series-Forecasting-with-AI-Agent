"""Products, sales, stock, deliveries and load history, with the views that readers use."""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None

SOURCE_KEY = ("date", "sku", "region", "channel", "pack_type")


def _create_source_table(name: str, *columns: sa.Column) -> None:
    op.create_table(
        name,
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("sku", sa.String(32), sa.ForeignKey("products.sku"), nullable=False),
        sa.Column("region", sa.String(32), nullable=False),
        sa.Column("channel", sa.String(32), nullable=False),
        sa.Column("pack_type", sa.String(32), nullable=False),
        *columns,
        sa.Column("batch_id", sa.Integer, sa.ForeignKey("ingest_batches.batch_id"), nullable=False),
        sa.PrimaryKeyConstraint(*SOURCE_KEY),
        sa.Index(f"ix_{name}_sku_date", "sku", "date"),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )


def upgrade() -> None:
    op.create_table(
        "ingest_batches",
        sa.Column("batch_id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("source", sa.String(255), nullable=False),
        sa.Column("file_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("rows_loaded", sa.Integer, nullable=False),
        sa.Column("rows_rejected", sa.Integer, nullable=False),
        sa.Column("loaded_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    op.create_table(
        "products",
        sa.Column("sku", sa.String(32), primary_key=True),
        sa.Column("brand", sa.String(64), nullable=False),
        sa.Column("segment", sa.String(64), nullable=False),
        sa.Column("category", sa.String(64), nullable=False),
        mysql_engine="InnoDB",
        mysql_charset="utf8mb4",
    )
    _create_source_table(
        "sales_daily",
        sa.Column("units_sold", sa.Integer, nullable=False),
        sa.Column("price_unit", sa.Numeric(10, 2), nullable=False),
        sa.Column("promotion_flag", sa.Boolean, nullable=False),
    )
    _create_source_table("stock_daily", sa.Column("stock_available", sa.Integer, nullable=False))
    _create_source_table(
        "deliveries",
        sa.Column("delivered_qty", sa.Integer, nullable=False),
        sa.Column("delivery_days", sa.Integer, nullable=False),
    )

    # Every source row, with its product details.
    op.execute(
        """
        CREATE VIEW v_sales AS
        SELECT s.date, s.sku, p.brand, p.segment, p.category, s.region, s.channel, s.pack_type,
               s.units_sold, s.price_unit, s.promotion_flag
        FROM sales_daily s
        JOIN products p ON p.sku = s.sku
        """
    )
    # One row per product per day: the same columns as the notebook's `sales` table.
    op.execute(
        """
        CREATE VIEW v_product_daily AS
        SELECT s.date, s.sku,
               CAST(SUM(s.units_sold) AS SIGNED) AS units_sold,
               CAST(SUM(k.stock_available) AS SIGNED) AS stock_available,
               CAST(SUM(d.delivered_qty) AS SIGNED) AS delivered_qty
        FROM sales_daily s
        JOIN stock_daily k USING (date, sku, region, channel, pack_type)
        JOIN deliveries d USING (date, sku, region, channel, pack_type)
        GROUP BY s.date, s.sku
        """
    )


def downgrade() -> None:
    op.execute("DROP VIEW v_product_daily")
    op.execute("DROP VIEW v_sales")
    for table in ("deliveries", "stock_daily", "sales_daily", "products", "ingest_batches"):
        op.drop_table(table)
