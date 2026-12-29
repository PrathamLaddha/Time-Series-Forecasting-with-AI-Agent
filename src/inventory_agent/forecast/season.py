"""The yearly curve of each product family.

One Fourier wave (a sine and a cosine of the time of year) is fitted per family by linear
regression. Dividing sales by the curve leaves each store's level, weekdays and trend for the model
to learn. Multiplying a forecast by it puts the season back.
"""

import numpy as np
import pandas as pd

# A family whose sales jumped, for example because stores began recording it, gets a curve only
# from the days after the jump, and only once there are two years of them. Otherwise the curve
# would mistake the jump for a season.
MIN_DAYS = 730
JUMP = 0.45  # on a log scale: up by over 57% or down by over 36% from one 28 days to the next

# Family to the weights of the sine and the cosine. A family without a curve has no season.
Curves = dict[str, tuple[float, float]]


def waves(dates: pd.DatetimeIndex) -> np.ndarray:
    angle = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    return np.column_stack([np.sin(angle), np.cos(angle)])


def steady_since(total: pd.Series) -> pd.Timestamp:
    """The first day after the last jump in a family's total sales."""
    # Bridge gaps of up to about a month, such as the earthquake days that are left out. As zeros
    # they would look like a jump down and up again. A longer gap is a real one.
    total = total.interpolate(limit=31).fillna(0)
    level = np.log1p(total.rolling(28).mean())
    jumps = (level - level.shift(28)).abs() > JUMP
    return total.index[0] if not jumps.any() else jumps[jumps].index[-1]


def fit(sales: pd.DataFrame) -> Curves:
    """Fit the curves. `sales` has a column per store and family, empty where not on sale."""
    dates = sales.index
    trend = np.arange(len(dates)) / 365.25
    weekdays = np.eye(7)[dates.day_of_week][:, 1:]
    inputs = np.column_stack([waves(dates), trend, weekdays])
    curves = {}
    for family in sales.columns.unique("family"):
        stores = sales.xs(family, axis=1, level="family")
        start = dates.get_loc(steady_since(stores.sum(axis=1, min_count=1)))
        if len(dates) - start < MIN_DAYS:
            continue
        # Solve one weighted regression per family. Taking off each store's averages leaves what
        # its stores share, and the weights stop small stores from drowning out large ones.
        size = inputs.shape[1]
        left, right = np.zeros((size, size)), np.zeros(size)
        for sold in stores.iloc[start:].to_numpy().T:
            known = sold > 0  # Logs, because a season multiplies sales. Zero has no log.
            if known.sum() < 365:
                continue
            x, y = inputs[start:][known], np.log(sold[known])
            x, y = x - x.mean(axis=0), y - y.mean()
            weight = np.nanmean(sold)
            left += weight * x.T @ x
            right += weight * x.T @ y
        if left.any():
            weights = np.linalg.lstsq(left, right, rcond=None)[0]
            curves[str(family)] = (float(weights[0]), float(weights[1]))
    return curves


def factors(curves: Curves, dates: pd.DatetimeIndex, series: pd.MultiIndex) -> pd.DataFrame:
    """How far each day is above or below a series' usual level: 1.2 means 20% above."""
    weights = [curves.get(family, (0.0, 0.0)) for family in series.get_level_values("family")]
    return pd.DataFrame(np.exp(waves(dates) @ np.array(weights).T), index=dates, columns=series)
