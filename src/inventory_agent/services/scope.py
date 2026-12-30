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
# A first sale this soon after the period starts is not a late start. Stores close on 1 January.
GRACE = pd.Timedelta(days=7)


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
    first_sales: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Total `rows` by the groups asked for.

    `rows` has `sales`, and whichever of `store`, `family` and `date` the groups need. `dates` are
    the days in the period that have figures, which the averages divide by. `first_sales` says when
    each group sold for the first time, in `first_sale_day`. Those that started partway through the
    period are marked, averaged from that day, and kept out of a ranking of the least sold.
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
    late = pd.Series(False, index=totals.index)
    if first_sales is not None:
        totals = totals.merge(first_sales, how="left")
        # Without any first sale, it never sold at all.
        late = ~(totals["first_sale_day"] <= dates[0] + GRACE)
        if not times:
            selling = [int((dates >= day).sum()) for day in totals["first_sale_day"]]
            totals["days"] = totals["days"].where(~late, selling)
    # No days means no sales either.
    totals["average_per_day"] = totals["sales"] / totals["days"].clip(lower=1)
    if total:
        totals["percent_of_total"] = 100 * totals["sales"] / total

    if (order or ("time" if times else "most")) == "time":
        totals = totals.sort_values(times + [name for name in group_by if name not in times])
    else:
        totals = totals.sort_values("sales", ascending=order == "least", kind="stable")
    late = late[totals.index]
    limit = max(1, min(limit, MAX_ROWS))
    if order == "least" and not times and late.any():
        result["started_partway"] = _records(totals[late].head(limit), late, times)
        totals = totals[~late]
    result["rows"] = _records(totals.head(limit), late, times)
    result["rows_in_all"] = len(totals)
    return result


def _records(rows: pd.DataFrame, late: pd.Series, times: list[str]) -> list[dict[str, Any]]:
    decimals = {"sales": 2, "average_per_day": 2, "percent_of_total": 1}
    rows = rows.round({name: n for name, n in decimals.items() if name in rows})
    for name in times:
        rows[name] = rows[name].astype(str)
    records = rows.to_dict(orient="records")
    for record, started_late in zip(records, late[rows.index], strict=True):
        day = record.pop("first_sale_day", None)
        if started_late:
            record["first_sale_day"] = "never" if pd.isna(day) else f"{day:%Y-%m-%d}"
    return records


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
