"""Read-only SQL, for questions that the other functions don't cover.

What protects the data is the MySQL login: it may only read the tables in `READABLE`. The checks
here only save time and memory.
"""

from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

SECONDS = 15
MAX_ROWS = 200

# What the login may read, with what the AI needs to know to use it.
READABLE = {
    "v_sales": (
        "One row per store, product family and day of past sales. Columns: date, store_nbr, city, "
        "state, store_type, cluster, family, sales (units sold), onpromotion (items of the family "
        "on promotion that day)."
    ),
    "stores": "One row per store: store_nbr, city, state, type, cluster.",
    "store_transactions": "Receipts per store and day: store_nbr, date, transactions.",
    "holidays": (
        "Holidays and events: date, type, locale (National, Regional or Local), locale_name (the "
        "country, state or city it applies to), description, transferred (1 if the day off was "
        "moved to another date)."
    ),
    "oil_prices": "Oil price per day in US dollars, with gaps: date, price.",
    "planned_promotions": (
        "Promotions planned for days after the sales end: store_nbr, family, date, onpromotion."
    ),
    "forecast_runs": (
        "Forecasts made earlier: run_id, model_id, made_at, sales_known_up_to, first_day, last_day."
    ),
    "forecast_values": "Their daily figures: run_id, store_nbr, family, date, sales.",
}


def run_sql(reader: Engine, query: str, limit: int = MAX_ROWS) -> dict[str, Any]:
    """Run one SELECT with the read-only login. Returns at most `limit` rows."""
    query = query.strip().rstrip(";").strip()
    if not query.lower().startswith(("select", "with", "(")):
        raise ValueError("Only one SELECT statement is allowed.")
    if "/*" in query:
        raise ValueError("Comments and optimizer hints are not allowed in the query.")
    limit = max(1, min(limit, MAX_ROWS))
    with reader.connect() as connection:
        try:
            # One row more than asked for shows whether there are others.
            connection.execute(
                text(
                    f"SET SESSION MAX_EXECUTION_TIME = {SECONDS * 1000}, "
                    f"SQL_SELECT_LIMIT = {limit + 1}"
                )
            )
            # Without parameters, the driver leaves percent signs in the query alone.
            result = connection.exec_driver_sql(query, execution_options={"no_parameters": True})
            columns = list(result.keys())
            rows = [[_plain(value) for value in row] for row in result.fetchmany(limit + 1)]
        except DBAPIError as error:
            number, message = (*error.orig.args, "", "")[:2]
            if number == 3024:
                message = f"The query took longer than {SECONDS} seconds. Narrow it down."
            raise ValueError(f"MySQL refused the query: {message}") from error
        finally:
            # The limits above belong to this query only.
            connection.invalidate()
    return {"columns": columns, "rows": rows[:limit], "more_rows": len(rows) > limit}


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (bytes, timedelta)):
        return str(value)
    return value
