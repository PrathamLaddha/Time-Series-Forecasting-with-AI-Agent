"""What a question is about: which stores, families and days, and how to add them up.

Past sales and forecasts both use this, so the same words mean the same thing in both.
"""

from dataclasses import dataclass, field
from datetime import date
from difflib import get_close_matches
from typing import Any, Literal, get_args

import pandas as pd
from sqlalchemy import Engine, text

StoreGroup = Literal["store", "city", "state", "store_type", "cluster"]
TimeGroup = Literal["day", "week", "month", "quarter", "year", "weekday"]
Group = Literal[StoreGroup, Literal["family"], TimeGroup]
Order = Literal["most", "least", "time"]

STORE_GROUPS = get_args(StoreGroup)
TIME_GROUPS = get_args(TimeGroup)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MAX_ROWS = 200


@dataclass
class Scope:
    """Every filter is optional, and an empty one means all."""

    stores: list[int] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    store_types: list[str] = field(default_factory=list)
    clusters: list[int] = field(default_factory=list)


def read_stores(engine: Engine) -> pd.DataFrame:
    query = (
        "SELECT store_nbr AS store, city, state, type AS store_type, cluster "
        "FROM stores ORDER BY store_nbr"
    )
    with engine.connect() as connection:
        return pd.read_sql(text(query), connection)


def read_families(engine: Engine) -> list[str]:
    # Reading them per store lets MySQL jump through the index instead of reading every sale.
    query = "SELECT DISTINCT store_nbr, family FROM sales_daily"
    with engine.connect() as connection:
        return sorted({family for _, family in connection.execute(text(query))})


def resolve(engine: Engine, scope: Scope) -> tuple[pd.DataFrame, list[str]]:
    """The stores, with their details, and the families that match every filter."""
    every_store = stores = read_stores(engine)
    for column, wanted in (
        ("store", scope.stores),
        ("city", scope.cities),
        ("state", scope.states),
        ("store_type", scope.store_types),
        ("cluster", scope.clusters),
    ):
        if wanted:
            names = _match(column.replace("_", " "), wanted, every_store[column].unique())
            stores = stores[stores[column].isin(names)]
    if stores.empty:
        raise ValueError("No store matches all of those filters together.")
    families = read_families(engine)
    if scope.families:
        families = _match("product family", scope.families, families)
    return stores, families


def _match(kind: str, wanted: list, known) -> list:
    """The known names for what was asked, ignoring capitals. Unknown ones are an error."""
    by_name = {str(name).casefold(): name for name in known}
    found = []
    for name in wanted:
        key = str(name).strip().casefold()
        if key not in by_name:
            near = get_close_matches(key, by_name, n=3, cutoff=0.5) or list(by_name)
            options = "; ".join(str(by_name[option]) for option in near)
            raise ValueError(f"There is no {kind} {name!r}. Try: {options}")
        found.append(by_name[key])
    return list(dict.fromkeys(found))


def add_up(
    rows: pd.DataFrame,
    dates: pd.DatetimeIndex,
    stores: pd.DataFrame,
    group_by: list[Group],
    order: Order | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Total `rows` by the groups asked for.

    `rows` has `sales`, and whichever of `store`, `family` and `date` the groups need. `dates` are
    the days in the period that have figures, which the averages divide by.
    """
    group_by = list(dict.fromkeys(group_by))
    total = float(rows["sales"].sum())
    result = {
        "total_sales": round(total, 2),
        "days": len(dates),
        "average_per_day": round(total / len(dates), 2),
    }
    if not group_by:
        return result

    if any(name in STORE_GROUPS for name in group_by):
        rows = rows.merge(stores, on="store")
    if times := [name for name in group_by if name in TIME_GROUPS]:
        rows = rows.assign(**{name: _period(rows["date"], name) for name in times})
    values = [name for name in ("sales", "promoted_items") if name in rows]
    totals = rows.groupby(group_by, as_index=False, observed=True)[values].sum()
    if times:
        calendar = pd.DataFrame({name: _period(dates.to_series(), name) for name in times})
        days = calendar.groupby(times, observed=True).size().rename("days").reset_index()
        totals = totals.merge(days, on=times)
    else:
        totals["days"] = len(dates)
    totals["average_per_day"] = totals["sales"] / totals["days"]
    if total:
        totals["percent_of_total"] = 100 * totals["sales"] / total

    if (order or ("time" if times else "most")) == "time":
        totals = totals.sort_values(times + [name for name in group_by if name not in times])
    else:
        totals = totals.sort_values("sales", ascending=order == "least", kind="stable")
    shown = totals.head(max(1, min(limit, MAX_ROWS)))
    decimals = {"sales": 2, "average_per_day": 2, "percent_of_total": 1}
    shown = shown.round({name: n for name, n in decimals.items() if name in shown})
    for name in times:
        shown[name] = shown[name].astype(str)
    result["rows"] = shown.to_dict(orient="records")
    result["rows_in_all"] = len(totals)
    return result


def _period(dates: pd.Series, name: TimeGroup) -> pd.Series:
    match name:
        case "day":
            return dates.dt.strftime("%Y-%m-%d")
        case "week":  # named after its Monday
            return (dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")).dt.strftime("%Y-%m-%d")
        case "month":
            return dates.dt.strftime("%Y-%m")
        case "quarter":
            return dates.dt.year.astype(str) + "-Q" + dates.dt.quarter.astype(str)
        case "year":
            return dates.dt.year
        case "weekday":
            names = dates.dt.day_of_week.map(dict(enumerate(WEEKDAYS)))
            return names.astype(pd.CategoricalDtype(WEEKDAYS, ordered=True))
    raise ValueError(f"Unknown period: {name}")


def check_dates(start: date | None, end: date | None) -> None:
    if start and end and start > end:
        raise ValueError("The first day is after the last day.")
