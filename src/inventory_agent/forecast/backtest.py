"""Measure the error the model would really have had.

For each past start day, a new model is trained on the sales up to that day only. It then forecasts
the days after, without knowing their promotions, and is compared with what sold.
"""

import numpy as np
import pandas as pd

from inventory_agent.forecast import model
from inventory_agent.forecast.data import Data

DISTANCES = (7, 28, 90)
# Six starts, 55 days apart, so that the 90-day tests together cover about a year.
STARTS = 6
DAYS_BETWEEN_STARTS = 55
METHODS = ("model", "last_week", "four_weeks")


def run(data: Data) -> pd.DataFrame:
    """The error of each method as a share of sales, for the first 7, 28 and 90 days.

    `daily` compares each store and family on each day. `total` compares its sum over the whole
    period.
    """
    last_start = data.sales.index[-1] - pd.Timedelta(days=max(DISTANCES))
    starts = [last_start - pd.Timedelta(days=DAYS_BETWEEN_STARTS * n) for n in range(STARTS)][::-1]
    if starts[0] < data.sales.index[0] + pd.Timedelta(days=2 * 365):
        raise ValueError("Testing the model needs about three and a half years of sales.")
    missed, sold = {}, {}
    for start in starts:
        known = data.until(start)
        actual = data.sales.loc[start + pd.Timedelta(days=1) :].iloc[: max(DISTANCES)].to_numpy()
        week = np.nan_to_num(known.sales.iloc[-7:].to_numpy())
        guesses = {
            "model": model.predict(model.train(known), known, len(actual)).to_numpy(),
            "last_week": week[np.arange(len(actual)) % 7],
            "four_weeks": model.recent_weekdays(known.sales, len(actual)),
        }
        recorded = ~np.isnan(actual)
        actual = np.nan_to_num(actual)
        for days in DISTANCES:
            real = actual[:days]
            sold[days] = sold.get(days, 0) + real.sum()
            for method, guess in guesses.items():
                off = np.where(recorded, guess, 0)[:days] - real
                for kind, value in (("daily", off), ("total", off.sum(axis=0))):
                    key = (days, f"{kind}_{method}")
                    missed[key] = missed.get(key, 0) + np.abs(value).sum()
    return pd.DataFrame(
        {
            "days": days,
            **{
                f"{kind}_{method}": float(missed[days, f"{kind}_{method}"] / sold[days])
                for kind in ("daily", "total")
                for method in METHODS
            },
        }
        for days in DISTANCES
    )


def describe(errors: pd.DataFrame) -> str:
    lines = [
        "Average miss per store and family, as a share of sales",
        "                 single day                      period total",
        "                 model  last week  four weeks    model  last week  four weeks",
    ]
    for row in errors.to_dict(orient="records"):
        lines.append(
            f"First {row['days']:>2} days  "
            f"{row['daily_model']:>8.1%}{row['daily_last_week']:>11.1%}"
            f"{row['daily_four_weeks']:>12.1%} {row['total_model']:>8.1%}"
            f"{row['total_last_week']:>11.1%}{row['total_four_weeks']:>12.1%}"
        )
    return "\n".join(lines)


def beats_last_week(errors: pd.DataFrame) -> bool:
    return bool(
        (errors["daily_model"] < errors["daily_last_week"]).all()
        and (errors["total_model"] < errors["total_last_week"]).all()
    )
