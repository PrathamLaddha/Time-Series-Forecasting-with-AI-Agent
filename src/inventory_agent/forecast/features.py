"""The model's inputs.

Each row answers: standing at the end of day `origin`, what will `sku` sell `days_ahead` days
later? Every input is an average that ends on or before the origin, or a fact about the calendar,
so the model cannot see the sales it is asked to predict. The sales averages here are of sales with
the yearly curve taken out; see season.py.
"""

import numpy as np
import pandas as pd

from inventory_agent.forecast.season import waves

# The furthest day the model is trained for: three months of any length.
MAX_DAYS_AHEAD = 92
YEAR = 364  # 52 whole weeks
RECENT_DAYS = 28

FEATURES = [
    "sku",
    "days_ahead",
    "day_of_week",
    "season_sin",
    "season_cos",
    "days_on_sale",
    "mean_7",
    "mean_28",
    "mean_91",
    "same_season_last_year",
    "change_last_year",
]


def _mean(history: pd.DataFrame, days: int) -> pd.DataFrame:
    """The average of the last `days` days, if at least half of them have sales data."""
    return history.rolling(days, min_periods=(days + 1) // 2).mean()


def build(history: pd.DataFrame, origins: pd.DatetimeIndex, days_ahead: range) -> pd.DataFrame:
    """One row per origin, day ahead and product, for products with enough recent sales."""
    if min(days_ahead) < 1 or max(days_ahead) > MAX_DAYS_AHEAD:
        raise ValueError(f"The model can look 1 to {MAX_DAYS_AHEAD} days ahead.")
    steps = np.asarray(days_ahead)
    origin = np.repeat(origins.to_numpy(), len(steps))
    ahead = np.tile(steps, len(origins))
    target = origin + ahead.astype("timedelta64[D]")

    def at(table: pd.DataFrame, dates: np.ndarray) -> np.ndarray:
        return table.reindex(dates).to_numpy().ravel()

    products = len(history.columns)
    dates = pd.DatetimeIndex(np.repeat(target, products))
    season = waves(dates)
    year = np.timedelta64(YEAR, "D")
    # Four weeks centred on the target day, a year earlier. It ends well before the origin.
    last_year = at(_mean(history, 29), target - year + np.timedelta64(14, "D"))
    rows = pd.DataFrame(
        {
            "origin": np.repeat(origin, products),
            "date": dates,
            "sku": pd.Categorical(
                np.tile(history.columns, len(target)), categories=sorted(history.columns)
            ),
            "days_ahead": np.repeat(ahead, products),
            "day_of_week": dates.day_of_week,
            "season_sin": season[:, 0],
            "season_cos": season[:, 1],
            "days_on_sale": at(history.notna().cumsum(), origin),
            "mean_7": at(_mean(history, 7), origin),
            "mean_28": at(_mean(history, RECENT_DAYS), origin),
            "mean_91": at(_mean(history, 91), origin),
            "same_season_last_year": last_year,
            "change_last_year": last_year / at(_mean(history, RECENT_DAYS), origin - year),
        }
    )
    return rows[rows["mean_28"].notna()].reset_index(drop=True)


def actual(history: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """What each row's product really sold on its target day."""
    return _look_up(history, rows["date"], rows["sku"])


def same_as_last_week(history: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """The baseline: sales on the latest known day that has the same weekday."""
    weeks = (rows["days_ahead"] - 1) // 7 + 1
    return _look_up(history, rows["date"] - pd.to_timedelta(weeks * 7, unit="D"), rows["sku"])


def _look_up(history: pd.DataFrame, dates: pd.Series, skus: pd.Series) -> np.ndarray:
    day = history.index.get_indexer(dates)
    values = history.to_numpy()[day, history.columns.get_indexer(skus.astype(object))]
    return np.where(day >= 0, values, np.nan)
