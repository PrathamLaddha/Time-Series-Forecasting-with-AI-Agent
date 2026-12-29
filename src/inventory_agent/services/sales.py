"""Past sales. The API uses this now, and the MCP tools will use the same function."""

from datetime import date
from typing import Any

from sqlalchemy import Engine, text


def get_daily_sales(
    engine: Engine, sku: str | None = None, on: date | None = None
) -> list[dict[str, Any]]:
    """Units sold, stock and deliveries per product per day, oldest first."""
    query = (
        "SELECT date, sku, units_sold, stock_available, delivered_qty "
        "FROM v_product_daily WHERE 1=1"
    )
    params: dict[str, Any] = {}
    if sku:
        query += " AND sku = :sku"
        params["sku"] = sku
    if on:
        query += " AND date = :on"
        params["on"] = on
    with engine.connect() as connection:
        rows = connection.execute(text(query + " ORDER BY date, sku"), params)
        return [dict(row) for row in rows.mappings()]
