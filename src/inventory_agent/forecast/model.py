"""Train the model, save it, and use it to forecast."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from inventory_agent.forecast import season
from inventory_agent.forecast.data import Data, usual_sales
from inventory_agent.forecast.features import CATEGORIES, MAX_DAYS_AHEAD, YEAR, Features

SETTINGS = {
    "objective": "tweedie",  # suits sales, which are often zero and sometimes very large
    "tweedie_variance_power": 1.2,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
ROUNDS = 250
# Practise forecasting from one day a week over the last two years, for a few random days ahead of
# each. Every day and distance would be about 100 million rows.
TRAINING_DAYS = 2 * 365
DAYS_BETWEEN_ORIGINS = 7
DISTANCES_PER_ORIGIN = 3


@dataclass
class Model:
    curves: season.Curves  # the yearly curve of each family
    booster: lgb.Booster  # what is left once the curve is taken out


def train(data: Data) -> Model:
    """Learn from every sale in `data`. Nothing after its last day is used."""
    curves = season.fit(usual_sales(data))
    features = Features(data, curves)
    last = len(data.sales) - 1
    random = np.random.default_rng(0)
    origins = np.arange(last - 1, max(last - TRAINING_DAYS, YEAR), -DAYS_BETWEEN_ORIGINS)
    if not len(origins):
        raise ValueError("Training needs more than a year of sales.")
    columns = np.arange(data.sales.shape[1])
    origin = np.repeat(origins, len(columns) * DISTANCES_PER_ORIGIN)
    series = np.tile(np.repeat(columns, DISTANCES_PER_ORIGIN), len(origins))
    ahead = random.integers(1, MAX_DAYS_AHEAD + 1, len(origin))
    past = origin + ahead <= last
    origin, series, ahead = origin[past], series[past], ahead[past]
    sold, level = features.sales[origin + ahead, series], features.level(origin, series)
    known = ~np.isnan(sold) & ~np.isnan(level)
    origin, series, ahead = origin[known], series[known], ahead[known]
    # Hide half of the promotions, so that the model also learns to do without a plan.
    rows = features.build(origin, series, ahead, random.random(len(origin)) < 0.5)
    label, weight = sold[known] / level[known], level[known]
    dataset = lgb.Dataset(rows, label=label, weight=weight, categorical_feature=CATEGORIES)
    return Model(curves, lgb.train(SETTINGS, dataset, num_boost_round=ROUNDS))


def recent_weekdays(sales: pd.DataFrame, days: int) -> np.ndarray:
    """The average of the last four weeks, by weekday, repeated for `days` days."""
    weeks = sales.iloc[-28:].to_numpy().reshape(4, 7, -1)
    known = (~np.isnan(weeks)).sum(axis=0)
    week = np.nansum(weeks, axis=0) / np.maximum(known, 1)
    return week[np.arange(days) % 7]


def predict(model: Model, data: Data, days: int) -> pd.DataFrame:
    """Sales for the `days` days after `data` ends, with a column per store and family."""
    features = Features(data, model.curves)
    count = data.sales.shape[1]
    origin = np.full(days * count, len(data.sales) - 1)
    series = np.tile(np.arange(count), days)
    ahead = np.repeat(np.arange(1, days + 1), count)
    level = features.level(origin, series)
    ratio = model.booster.predict(features.build(origin, series, ahead))
    # A store that has stopped selling a family has no level, and is expected to sell none.
    learned = np.nan_to_num(ratio * level * features.factors[origin + ahead, series])
    # Averaging with the recent weekdays gave better totals in the tests than either alone.
    values = (learned.reshape(days, count) + recent_weekdays(data.sales, days)) / 2
    dates = pd.date_range(data.sales.index[-1] + pd.Timedelta(days=1), periods=days, name="date")
    return pd.DataFrame(values, index=dates, columns=data.sales.columns)


def forecast(
    model: Model, data: Data, days: int, store: int | None = None, family: str | None = None
) -> pd.DataFrame:
    """One row per day, store and family, for the `days` days after the last day of sales."""
    if not 1 <= days <= MAX_DAYS_AHEAD:
        raise ValueError(f"Ask for 1 to {MAX_DAYS_AHEAD} days.")
    series = data.sales.columns
    if store is not None and store not in series.unique("store_nbr"):
        raise ValueError(f"No such store: {store}")
    if family is not None and family not in series.unique("family"):
        raise ValueError(f"No such family: {family}. Use one of: {', '.join(series.unique(1))}")
    wide = predict(model, data, days)
    rows = wide.melt(ignore_index=False, value_name="sales").reset_index()
    if store is not None:
        rows = rows[rows["store_nbr"] == store]
    if family is not None:
        rows = rows[rows["family"] == family]
    return rows.sort_values(["date", "store_nbr", "family"], ignore_index=True)


@dataclass
class ModelInfo:
    model_id: str
    trained_at: str
    data_until: str
    errors: list[dict]  # from the backtest: one entry per test distance


def save(model: Model, data: Data, errors: pd.DataFrame, folder: Path) -> Path:
    """Write the model to its own new folder. Earlier models are kept."""
    now = datetime.now(UTC)
    info = ModelInfo(
        model_id=now.strftime("store-sales-%Y%m%dT%H%M%S%fZ"),
        trained_at=now.isoformat(timespec="seconds"),
        data_until=f"{data.sales.index[-1]:%Y-%m-%d}",
        errors=errors.to_dict(orient="records"),
    )
    path = folder / info.model_id
    path.mkdir(parents=True)
    model.booster.save_model(path / "model.txt")
    (path / "season.json").write_text(json.dumps(model.curves, indent=2))
    # Written last: a folder without info.json is an unfinished save, and is ignored.
    (path / "info.json").write_text(json.dumps(asdict(info), indent=2))
    return path


def load_latest(folder: Path) -> tuple[Model, ModelInfo]:
    # The prefix leaves out models for other data, which earlier versions saved here.
    saved = sorted(folder.glob("store-sales-*/info.json"))
    if not saved:
        raise ValueError(f"No trained model in {folder}. Run `inventory-agent train` first.")
    path = saved[-1].parent
    curves = json.loads((path / "season.json").read_text())
    booster = lgb.Booster(model_file=path / "model.txt")
    model = Model({family: tuple(weights) for family, weights in curves.items()}, booster)
    return model, ModelInfo(**json.loads(saved[-1].read_text()))
