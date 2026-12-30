"""What the database holds, for the AI to read before it answers."""

from datetime import timedelta
from typing import Any

from sqlalchemy import Engine

from inventory_agent.forecast.features import MAX_DAYS_AHEAD
from inventory_agent.services.sales import read_dates
from inventory_agent.services.scope import read_families, read_stores
from inventory_agent.services.sql import READABLE


def describe_data(engine: Engine, sql_allowed: bool) -> dict[str, Any]:
    dates = read_dates(engine)
    if dates.empty:
        raise ValueError("There are no sales in the database. Run `inventory-agent load`.")
    stores = read_stores(engine)
    last = dates[-1]
    result = {
        "about": "Daily sales of a grocery chain in Ecuador, per store and product family.",
        "sales_first_day": f"{dates[0]:%Y-%m-%d}",
        "sales_last_day": f"{last:%Y-%m-%d}",
        "forecast_first_day": f"{last + timedelta(days=1):%Y-%m-%d}",
        "forecast_last_day": f"{last + timedelta(days=MAX_DAYS_AHEAD):%Y-%m-%d}",
        "what_sales_means": (
            "Units sold, not money. Some are fractions, because some products are sold by weight."
        ),
        "not_in_the_data": (
            "Prices, revenue, profit, stock levels, deliveries, supplier lead times, customers and "
            "single products within a family."
        ),
        "families": read_families(engine),
        "stores": [
            f"{row.store}: {row.city}, {row.state}, type {row.store_type}, cluster {row.cluster}"
            for row in stores.itertuples()
        ],
    }
    if sql_allowed:
        result["tables_for_run_sql"] = READABLE
    return result
