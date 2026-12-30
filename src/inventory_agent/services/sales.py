"""Past sales, for the API and the MCP tools."""

import math
from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy import Engine, bindparam, text

from inventory_agent.services.scope import (
    STORE_GROUPS,
    TIME_GROUPS,
    Group,
    Order,
    Scope,
    add_up,
    check_dates,
    resolve,
)

# The most figures to bring back from MySQL for one question.
MAX_FIGURES = 200_000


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


def read_dates(engine: Engine, start: date | None = None, end: date | None = None):
    """The days in the period that have sales. The stores close on 25 December, for example."""
    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT DISTINCT date FROM sales_daily WHERE date BETWEEN :start AND :end"),
            {"start": start or date.min, "end": end or date.max},
        )
        return pd.DatetimeIndex(sorted(day for (day,) in rows), name="date")


def get_sales(
    engine: Engine,
    scope: Scope,
    start: date | None = None,
    end: date | None = None,
    group_by: list[Group] | None = None,
    order: Order | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Past sales, added up by the groups asked for."""
    group_by = group_by or []
    check_dates(start, end)
    stores, families = resolve(engine, scope)
    dates = read_dates(engine, start, end)
    if dates.empty:
        everything = read_dates(engine)
        if everything.empty:
            raise ValueError("There are no sales in the database. Run `inventory-agent load`.")
        raise ValueError(
            f"There are no sales in that period. Sales run from {everything[0]:%Y-%m-%d} "
            f"to {everything[-1]:%Y-%m-%d}."
        )

    keys = {}
    if any(name in STORE_GROUPS for name in group_by):
        keys["store"] = ("store_nbr", len(stores))
    if "family" in group_by:
        keys["family"] = ("family", len(families))
    if any(name in TIME_GROUPS for name in group_by):
        keys["date"] = ("date", len(dates))
    if math.prod(size for _, size in keys.values()) > MAX_FIGURES:
        raise ValueError(
            "That is too detailed to add up at once. Use fewer groups, a shorter period, or fewer "
            "stores or families."
        )
    columns = "".join(f"{column} AS {name}, " for name, (column, _) in keys.items())
    query = (
        f"SELECT {columns}SUM(sales) AS sales, CAST(SUM(onpromotion) AS SIGNED) AS promoted_items "
        # Adding up in date order would look up every row one by one, which is much slower.
        "FROM sales_daily IGNORE INDEX FOR GROUP BY (ix_sales_daily_date) "
        "WHERE date BETWEEN :start AND :end AND store_nbr IN :stores AND family IN :families"
    )
    if keys:
        query += f" GROUP BY {', '.join(column for column, _ in keys.values())}"
    with engine.connect() as connection:
        rows = pd.read_sql(
            text(query).bindparams(
                bindparam("stores", expanding=True), bindparam("families", expanding=True)
            ),
            connection,
            params={
                "start": dates[0].date(),
                "end": dates[-1].date(),
                "stores": stores["store"].tolist(),
                "families": families,
            },
            parse_dates=["date"] if "date" in keys else None,
        ).fillna({"sales": 0, "promoted_items": 0})
    return {
        "first_day": f"{dates[0]:%Y-%m-%d}",
        "last_day": f"{dates[-1]:%Y-%m-%d}",
        **add_up(rows, dates, stores, group_by, order, limit),
    }
