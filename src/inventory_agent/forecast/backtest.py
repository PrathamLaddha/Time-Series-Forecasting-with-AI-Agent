"""Measure the error the model would really have had.

For each past start day, a new model is trained on the sales up to that day only. It then forecasts
the days after, and those forecasts are compared with what sold.
"""

import pandas as pd

from inventory_agent.forecast import model
from inventory_agent.forecast.features import RECENT_DAYS, actual, same_as_last_week

DISTANCES = (7, 28, 90)
# Six starts, 55 days apart, so that the 90-day tests together cover about a year.
STARTS = 6
DAYS_BETWEEN_STARTS = 55
METHODS = ("model", "last_week", "mean_28")


def run(history: pd.DataFrame, categories: pd.Series) -> pd.DataFrame:
    """Every test forecast: one row per start day, product and day ahead."""
    last_start = history.index[-1] - pd.Timedelta(days=max(DISTANCES))
    first_start = last_start - pd.Timedelta(days=DAYS_BETWEEN_STARTS * (STARTS - 1))
    if first_start < history.index[0] + pd.Timedelta(days=365):
        raise ValueError("Testing the model needs about two years of sales history.")
    starts = pd.date_range(first_start, last_start, periods=STARTS)
    tests = []
    for start in starts:
        known = history.loc[:start]
        trained = model.train(known, categories)
        rows = model.predict(trained, known, categories, max(DISTANCES))
        rows = rows.rename(columns={"units": "model"})
        rows["last_week"] = same_as_last_week(known, rows)
        rows["mean_28"] = rows["sku"].astype(object).map(known.tail(RECENT_DAYS).mean())
        rows["sold"] = actual(history, rows)
        tests.append(rows[["origin", "date", "sku", "days_ahead", "sold", *METHODS]])
    return pd.concat(tests, ignore_index=True).dropna()


def summarise(tests: pd.DataFrame) -> pd.DataFrame:
    """Error as a share of units sold, for the first 7, 28 and 90 days.

    `daily` compares each product on each day. `total` compares each product's sum over the whole
    period, which is what matters for ordering stock.
    """
    summary = []
    for days in DISTANCES:
        daily = tests[tests["days_ahead"] <= days]
        totals = daily.groupby(["origin", "sku"], observed=True)[["sold", *METHODS]].sum()
        line = {"days": days}
        for name, frame in (("daily", daily), ("total", totals)):
            for method in METHODS:
                missed = (frame[method] - frame["sold"]).abs().sum()
                line[f"{name}_{method}"] = float(missed / frame["sold"].sum())
        summary.append(line)
    return pd.DataFrame(summary)


def describe(summary: pd.DataFrame) -> str:
    lines = [
        "Error as a share of units sold     per product per day     per product, period total",
        "                                   model   last week       model   last week",
    ]
    for row in summary.to_dict(orient="records"):
        lines.append(
            f"First {row['days']:>2} days                      "
            f"{row['daily_model']:>6.1%}      {row['daily_last_week']:>6.1%}"
            f"      {row['total_model']:>6.1%}      {row['total_last_week']:>6.1%}"
        )
    return "\n".join(lines)


def beats_last_week(summary: pd.DataFrame) -> bool:
    return bool(
        (summary["daily_model"] < summary["daily_last_week"]).all()
        and (summary["total_model"] < summary["total_last_week"]).all()
    )
