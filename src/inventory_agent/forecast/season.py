"""The yearly curve of each product category.

One Fourier wave (a sine and a cosine of the time of year) is fitted per category by linear
regression. Dividing sales by the curve leaves each product's level and trend for the model to
learn. Multiplying a forecast by it puts the season back.
"""

import numpy as np
import pandas as pd

# A curve fitted to less than a whole year would be a guess for the months it has not seen.
MIN_DAYS = 365

# Category to the weights of the sine and the cosine. A category without a curve has no season.
Curves = dict[str, tuple[float, float]]


def waves(dates: pd.DatetimeIndex) -> np.ndarray:
    angle = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    return np.column_stack([np.sin(angle), np.cos(angle)])


def fit(history: pd.DataFrame, categories: pd.Series) -> Curves:
    """Fit the curves to the sales in `history`. `categories` maps each sku to its category."""
    wave = pd.DataFrame(waves(history.index), index=history.index)
    curves = {}
    for category, skus in history.columns.groupby(categories.reindex(history.columns)).items():
        if history[skus].notna().any(axis=1).sum() < MIN_DAYS:
            continue
        xs, ys = [], []
        for sku in skus:
            # Logs, because a season multiplies sales. Days with none have no log.
            sold = np.log(history[sku][history[sku] > 0])
            x = wave.loc[sold.index]
            # Taking off each product's averages leaves the season its category shares.
            xs.append(x - x.mean())
            ys.append(sold - sold.mean())
        weights = np.linalg.lstsq(np.vstack(xs), np.concatenate(ys), rcond=None)[0]
        curves[str(category)] = (float(weights[0]), float(weights[1]))
    return curves


def factors(
    curves: Curves, categories: pd.Series, dates: pd.DatetimeIndex, skus: pd.Index
) -> pd.DataFrame:
    """How far each day is above or below a product's usual level: 1.2 means 20% above."""
    weights = [curves.get(category, (0.0, 0.0)) for category in categories.reindex(skus)]
    return pd.DataFrame(np.exp(waves(dates) @ np.array(weights).T), index=dates, columns=skus)
