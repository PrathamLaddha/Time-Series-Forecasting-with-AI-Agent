"""What the forecast needs from the database, in the shape its code uses."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

SERIES = ["store_nbr", "family"]


@dataclass
class Data:
    """`sales` and `promotions` have one row per day and one column per store and family."""

    sales: pd.DataFrame
    promotions: pd.DataFrame  # can run past the last day of sales, where promotions are planned
    stores: pd.DataFrame  # one row per store
    holidays: pd.DataFrame

    def until(self, day: pd.Timestamp) -> "Data":
        """What was known at the end of `day`. Holidays are known in advance; promotions may not
        be, so they are left out."""
        return replace(self, sales=self.sales.loc[:day], promotions=self.promotions.loc[:day])


def to_wide(rows: pd.DataFrame, value: str) -> pd.DataFrame:
    return rows.pivot(index="date", columns=SERIES, values=value).astype("float64").asfreq("D")


def read_data(engine: Engine, last_days: int | None = None) -> Data:
    """Read everything, or only the last days of sales, which is enough to forecast."""
    with engine.connect() as connection:
        last = connection.execute(text("SELECT MAX(date) FROM sales_daily")).scalar_one()
        if last is None:
            raise ValueError("There are no sales in the database. Run `inventory-agent load`.")
        since = pd.Timestamp(last) - pd.Timedelta(days=last_days) if last_days else pd.Timestamp(0)
        rows = pd.read_sql(
            text(
                "SELECT date, store_nbr, family, sales, onpromotion FROM sales_daily "
                "WHERE date > :since"
            ),
            connection,
            params={"since": since.date()},
            parse_dates=["date"],
        )
        planned = pd.read_sql(
            text(
                "SELECT date, store_nbr, family, onpromotion FROM planned_promotions "
                "WHERE date > :last"
            ),
            connection,
            params={"last": last},
            parse_dates=["date"],
        )
        stores = pd.read_sql(text("SELECT * FROM stores"), connection, index_col="store_nbr")
        holidays = pd.read_sql(text("SELECT * FROM holidays"), connection, parse_dates=["date"])
    sales = to_wide(rows, "sales")
    promotions = to_wide(rows, "onpromotion")
    if len(planned):
        planned = to_wide(planned, "onpromotion").reindex(columns=promotions.columns)
        promotions = pd.concat([promotions, planned]).asfreq("D")
    return Data(sales, promotions, stores, holidays)


def on_sale(sales: pd.DataFrame, days: int = 91) -> pd.DataFrame:
    """Sales, but empty on days when a store had sold none of the family for `days` days.

    Those zeros mean that the store did not carry it, not that nobody wanted it.
    """
    sold = sales.fillna(0).rolling(days, min_periods=1).sum() > 0
    return sales.where(sold)


def disaster_days(holidays: pd.DataFrame) -> pd.DatetimeIndex:
    """The month after the April 2016 earthquake, when relief buying distorted sales."""
    return pd.DatetimeIndex(
        holidays.loc[holidays["description"].str.startswith("Terremoto"), "date"].unique()
    )


def usual_sales(data: Data) -> pd.DataFrame:
    """The sales to learn from: only while on sale, and without the disaster days."""
    sales = on_sale(data.sales)
    sales.loc[sales.index.isin(disaster_days(data.holidays))] = np.nan
    return sales


def day_types(
    holidays: pd.DataFrame, stores: pd.DataFrame, dates: pd.DatetimeIndex, series: pd.MultiIndex
) -> tuple[np.ndarray, np.ndarray]:
    """For each day and series: 1 on a holiday there, 2 on a working day that makes up for a bridge
    day. For each day: 1 if there is an event, such as Black Friday."""
    place = stores.loc[series.get_level_values("store_nbr")]
    kinds = np.zeros((len(dates), len(series)), dtype="int8")
    events = np.zeros(len(dates), dtype="int8")
    current = holidays[~holidays["transferred"].astype(bool) & holidays["date"].isin(dates)]
    for row in current.itertuples():
        day = dates.get_loc(row.date)
        if row.type == "Event":
            events[day] = 1
        elif row.type == "Work Day":
            kinds[day] = 2
        elif row.locale == "National":
            kinds[day] = 1
        else:
            here = place["state" if row.locale == "Regional" else "city"] == row.locale_name
            kinds[day, here.to_numpy()] = 1
    return kinds, events
