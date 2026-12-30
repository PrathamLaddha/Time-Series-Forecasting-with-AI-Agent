"""Saved forecasts, and the log of questions asked in plain language."""

import sqlalchemy as sa
from alembic import op

revision = "query_engine_1"
down_revision = "store_sales_1"

OPTIONS = {"mysql_engine": "InnoDB", "mysql_charset": "utf8mb4"}


def upgrade() -> None:
    op.create_table(
        "forecast_runs",
        sa.Column("run_id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("model_id", sa.String(64), nullable=False),
        sa.Column("made_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("sales_known_up_to", sa.Date, nullable=False),
        sa.Column("first_day", sa.Date, nullable=False),
        sa.Column("last_day", sa.Date, nullable=False),
        **OPTIONS,
    )
    op.create_table(
        "forecast_values",
        sa.Column("run_id", sa.Integer, sa.ForeignKey("forecast_runs.run_id"), nullable=False),
        sa.Column("store_nbr", sa.Integer, sa.ForeignKey("stores.store_nbr"), nullable=False),
        sa.Column("family", sa.String(64), nullable=False),
        sa.Column("date", sa.Date, nullable=False),
        sa.Column("sales", sa.Double, nullable=False),
        sa.PrimaryKeyConstraint("run_id", "store_nbr", "family", "date"),
        **OPTIONS,
    )
    op.create_table(
        "question_log",
        sa.Column("question_id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("asked_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("question", sa.Text, nullable=False),
        sa.Column("answer", sa.Text, nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("tool_calls", sa.JSON, nullable=False),
        sa.Column("tokens", sa.Integer, nullable=False),
        sa.Column("seconds", sa.Double, nullable=False),
        **OPTIONS,
    )


def downgrade() -> None:
    for table in ("question_log", "forecast_values", "forecast_runs"):
        op.drop_table(table)
