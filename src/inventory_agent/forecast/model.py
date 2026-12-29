"""Train the model, save it, and use it to forecast."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from inventory_agent.forecast import season
from inventory_agent.forecast.features import FEATURES, MAX_DAYS_AHEAD, actual, build

SETTINGS = {
    "objective": "regression",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 200,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "feature_fraction": 0.7,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
ROUNDS = 300
# Practise forecasting from one day in every seven. Using every day adds time, not information.
DAYS_BETWEEN_ORIGINS = 7


@dataclass
class Model:
    curves: season.Curves  # the yearly curve of each category
    booster: lgb.Booster  # what is left once the curve is taken out


def train(history: pd.DataFrame, categories: pd.Series) -> Model:
    """Learn from every sale in `history`. Nothing after its last day is used."""
    curves = season.fit(history, categories)
    history = history / season.factors(curves, categories, history.index, history.columns)
    origins = history.index[::-1][1::DAYS_BETWEEN_ORIGINS][::-1]
    rows = build(history, origins, range(1, MAX_DAYS_AHEAD + 1))
    sold = actual(history, rows)
    known = ~np.isnan(sold)
    if not known.any():
        raise ValueError("There is not enough sales history to train on.")
    data = lgb.Dataset(rows.loc[known, FEATURES], label=sold[known])
    return Model(curves, lgb.train(SETTINGS, data, num_boost_round=ROUNDS))


def predict(model: Model, history: pd.DataFrame, categories: pd.Series, days: int) -> pd.DataFrame:
    """Units for the `days` days after `history` ends, for products with enough recent sales."""
    last = history.index[-1]
    dates = pd.date_range(history.index[0], last + pd.Timedelta(days=days))
    factors = season.factors(model.curves, categories, dates, history.columns)
    rows = build(history / factors.loc[:last], history.index[-1:], range(1, days + 1))
    units = model.booster.predict(rows[FEATURES]) * actual(factors, rows)
    return rows[["origin", "date", "sku", "days_ahead"]].assign(units=np.clip(units, 0, None))


def forecast(
    model: Model,
    history: pd.DataFrame,
    categories: pd.Series,
    days: int,
    skus: list[str] | None = None,
) -> pd.DataFrame:
    """Units per product per day, for the `days` days after the last day in `history`.

    A product needs sales on at least 14 of the last 28 days. Asking for one that has not raises
    an error; when no products are named, those without enough sales are left out.
    """
    if not 1 <= days <= MAX_DAYS_AHEAD:
        raise ValueError(f"Ask for 1 to {MAX_DAYS_AHEAD} days.")
    if unknown := sorted(set(skus or []) - set(history.columns)):
        raise ValueError(f"No such product: {', '.join(unknown)}")
    rows = predict(model, history, categories, days)
    if skus:
        rows = rows[rows["sku"].isin(skus)]
        if short := sorted(set(skus) - set(rows["sku"])):
            raise ValueError(f"Not enough recent sales to forecast: {', '.join(short)}")
    return rows[["date", "sku", "units"]].astype({"sku": object}).reset_index(drop=True)


@dataclass
class ModelInfo:
    model_id: str
    trained_at: str
    data_until: str
    products: int
    errors: list[dict]  # from the backtest: one entry per test distance


def save(model: Model, history: pd.DataFrame, errors: pd.DataFrame, folder: Path) -> Path:
    """Write the model to its own new folder. Earlier models are kept."""
    now = datetime.now(UTC)
    info = ModelInfo(
        model_id=now.strftime("%Y%m%dT%H%M%S%fZ"),
        trained_at=now.isoformat(timespec="seconds"),
        data_until=f"{history.index[-1]:%Y-%m-%d}",
        products=len(history.columns),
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
    saved = sorted(folder.glob("*/info.json"))
    if not saved:
        raise ValueError(f"No trained model in {folder}. Run `inventory-agent train` first.")
    info = ModelInfo(**json.loads(saved[-1].read_text()))
    curves = saved[-1].with_name("season.json")
    if not curves.exists():
        raise ValueError("The saved model is from an older version. Run `inventory-agent train`.")
    booster = lgb.Booster(model_file=saved[-1].with_name("model.txt"))
    return Model({k: tuple(v) for k, v in json.loads(curves.read_text()).items()}, booster), info
