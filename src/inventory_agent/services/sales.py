"""Past sales. The API uses this now, and the MCP tools will use the same function."""

from datetime import date
from typing import Any

from sqlalchemy import Engine, text


def get_daily_sales(
    engine: Engine,
    store: int | None = None,
    family: str | None = None,
    start: date | None = None,
    end: date | None = None,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Sales per store, product family and day, oldest first. `start` and `end` are included."""
    filters = {
        "store_nbr = :store": store,
        "family = :family": family,
        "date >= :start": start,
        "date <= :end": end,
    }
    used = {rule: value for rule, value in filters.items() if value is not None}
    where = f"WHERE {' AND '.join(used)} " if used else ""
    params = {rule.split(":")[1]: value for rule, value in used.items()}
    query = (
        f"SELECT date, store_nbr, city, family, sales, onpromotion FROM v_sales {where}"
        "ORDER BY date, store_nbr, family LIMIT :limit"
    )
    with engine.connect() as connection:
        rows = connection.execute(text(query), {**params, "limit": limit})
        return [dict(row) for row in rows.mappings()]
