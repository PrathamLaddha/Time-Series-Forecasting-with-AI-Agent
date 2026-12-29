"""The model's inputs.

Each row answers: standing at the end of day `origin`, what will this store sell of this family
`days_ahead` days later, compared with its level over the last 28 days? Every input about sales ends
on or before the origin. The others are known in advance: the calendar, the store, and promotions
where they are planned.
"""

import numpy as np
import pandas as pd

from inventory_agent.forecast import season
from inventory_agent.forecast.data import Data, day_types, usual_sales

# The furthest day the model is trained for: three months of any length.
MAX_DAYS_AHEAD = 92
YEAR = 364  # 52 whole weeks
# Enough past days to work out every input: a year, the averages before it, and 91 days for on_sale.
DAYS_NEEDED = YEAR + 28 + 91 + 7

CATEGORIES = ["store", "family", "store_type", "cluster", "day_of_week"]


def _mean(sales: pd.DataFrame, days: int) -> np.ndarray:
    return sales.rolling(days, min_periods=days // 3).mean().to_numpy()


def _at(table: np.ndarray, day: np.ndarray, series: np.ndarray) -> np.ndarray:
    """The values on those days, and nothing for days outside the table."""
    inside = (day >= 0) & (day < len(table))
    values = table[np.clip(day, 0, len(table) - 1), series]
    return np.where(inside, values, np.nan)


class Features:
    """Prepares the averages once, then builds rows for any origins, series and days ahead.

    Origins and series are positions in the days and columns of `data.sales`.
    """

    def __init__(self, data: Data, curves: season.Curves):
        days, self.series = data.sales.index, data.sales.columns
        self.dates = pd.date_range(days[0], days[-1] + pd.Timedelta(days=MAX_DAYS_AHEAD + 1))
        self.factors = season.factors(curves, self.dates, self.series).to_numpy()
        sales = usual_sales(data) / self.factors[: len(days)]
        self.sales = sales.to_numpy()
        self.mean_7, self.mean_28, self.mean_91 = (_mean(sales, n) for n in (7, 28, 91))
        weeks = np.stack([sales.shift(7 * week).to_numpy() for week in range(6)])
        known = (~np.isnan(weeks)).sum(axis=0)
        self.same_weekday = np.where(known, np.nansum(weeks, axis=0) / np.maximum(known, 1), np.nan)
        promotions = data.promotions.reindex(self.dates)
        self.promotions = promotions.to_numpy()
        self.usual_promotions = _mean(promotions.loc[: days[-1]], 28)
        self.kinds, self.events = day_types(data.holidays, data.stores, self.dates, self.series)
        stores = self.series.get_level_values("store_nbr")
        place = data.stores.loc[stores]
        self.about = {
            "store": pd.Categorical(stores),
            "family": pd.Categorical(self.series.get_level_values("family")),
            "store_type": pd.Categorical(place["type"]),
            "cluster": pd.Categorical(place["cluster"]),
        }

    def level(self, origin: np.ndarray, series: np.ndarray) -> np.ndarray:
        """Average sales over the last 28 days with the season taken out. Empty if not on sale."""
        level = self.mean_28[origin, series]
        return np.where(level > 0, level + 0.1, np.nan)  # 0.1 keeps ratios of tiny sales in check

    def build(
        self,
        origin: np.ndarray,
        series: np.ndarray,
        days_ahead: np.ndarray,
        promotions_known: np.ndarray | bool = True,
    ) -> pd.DataFrame:
        level = self.level(origin, series)
        target = origin + days_ahead
        last_same_weekday = target - 7 * ((days_ahead - 1) // 7 + 1)
        year_ago = target - YEAR
        level_year_ago = _at(self.mean_28, origin - YEAR, series) + 0.1
        dates = self.dates[target]
        promotions = np.where(promotions_known, self.promotions[target, series], np.nan)
        return pd.DataFrame(
            {
                **{name: values[series] for name, values in self.about.items()},
                "day_of_week": pd.Categorical(dates.day_of_week, categories=range(7)),
                "days_ahead": days_ahead,
                "day_of_month": dates.day,
                "days_to_month_end": dates.days_in_month - dates.day,
                "day_of_year": dates.day_of_year,
                "holiday": self.kinds[target, series],
                "holiday_before": self.kinds[target - 1, series],
                "holiday_after": self.kinds[target + 1, series],
                "event": self.events[target],
                "log_level": np.log(level),
                "week_to_level": self.mean_7[origin, series] / level,
                "quarter_to_level": self.mean_91[origin, series] / level,
                "weekday_to_level": self.same_weekday[last_same_weekday, series] / level,
                "last_year_day": _at(self.sales, year_ago, series) / level_year_ago,
                "last_year_week": _at(self.mean_7, year_ago + 3, series) / level_year_ago,
                "promotions": promotions,
                "usual_promotions": self.usual_promotions[origin, series],
            }
        )
