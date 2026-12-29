"""Stores, sales, promotions, transactions, holidays and oil prices, with the sales view."""

import sqlalchemy as sa
from alembic import op

# Not "0001", which databases made by the first version of this project already carry.
revision = "store_sales_1"
down_revision = None

OPTIONS = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}


def _store() -> sa.Column:
    return sa.Column("store_nbr", sa.Integer, sa.ForeignKey("stores.store_nbr"), nullable=False)


def _date() -> sa.Column:
    return sa.Column("date", sa.Date, nullable=False)


def upgrade() -> None:
    op.create_table(
        "ingest_batches",
        sa.Column("batch_id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("source", sa.String(255), nullable=False),
        sa.Column("file_hash", sa.String(64), nullable=False),
        sa.Column("rows_loaded", sa.Integer, nullable=False),
        sa.Column("rows_rejected", sa.Integer, nullable=False),
        sa.Column("loaded_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("source", "file_hash"),
        **OPTIONS,
    )
    op.create_table(
        "stores",
        sa.Column("store_nbr", sa.Integer, primary_key=True, autoincrement=False),
        sa.Column("city", sa.String(64), nullable=False),
        sa.Column("state", sa.String(64), nullable=False),
        sa.Column("type", sa.String(64), nullable=False),
        sa.Column("cluster", sa.Integer, nullable=False),
        **OPTIONS,
    )
    for name, *values in (
        ("sales_daily", sa.Column("sales", sa.Double, nullable=False)),
        ("planned_promotions",),
    ):
        op.create_table(
            name,
            _store(),
            sa.Column("family", sa.String(64), nullable=False),
            _date(),
            *values,
            sa.Column("onpromotion", sa.Integer, nullable=False),
            sa.PrimaryKeyConstraint("store_nbr", "family", "date"),
            sa.Index(f"ix_{name}_date", "date"),
            **OPTIONS,
        )
    op.create_table(
        "store_transactions",
        _store(),
        _date(),
        sa.Column("transactions", sa.Integer, nullable=False),
        sa.PrimaryKeyConstraint("store_nbr", "date"),
        **OPTIONS,
    )
    op.create_table(
        "holidays",
        _date(),
        sa.Column("locale_name", sa.String(64), nullable=False),
        sa.Column("description", sa.String(128), nullable=False),
        sa.Column("type", sa.String(64), nullable=False),
        sa.Column("locale", sa.String(64), nullable=False),
        sa.Column("transferred", sa.Boolean, nullable=False),
        sa.PrimaryKeyConstraint("date", "locale_name", "description"),
        **OPTIONS,
    )
    op.create_table(
        "oil_prices",
        sa.Column("date", sa.Date, primary_key=True),
        sa.Column("price", sa.Double),
        **OPTIONS,
    )
    op.execute(
        """
        CREATE VIEW v_sales AS
        SELECT s.date, s.store_nbr, t.city, t.state, t.type AS store_type, t.cluster, s.family,
               s.sales, s.onpromotion
        FROM sales_daily s
        JOIN stores t ON t.store_nbr = s.store_nbr
        """
    )


def downgrade() -> None:
    op.execute("DROP VIEW v_sales")
    for table in (
        "oil_prices",
        "holidays",
        "store_transactions",
        "planned_promotions",
        "sales_daily",
        "stores",
        "ingest_batches",
    ):
        op.drop_table(table)
