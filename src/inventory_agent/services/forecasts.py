"""Forecasts, worked out when someone asks, and saved so they can be checked later."""

from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any

import pandas as pd
from sqlalchemy import Engine, func, select

from inventory_agent.db import tables
from inventory_agent.services.scope import Group, Order, Scope, add_up, check_dates, resolve


class Forecasts:
    """Keeps the model and the recent sales between questions, until either one changes."""

    def __init__(self, engine: Engine, models_dir: Path):
        self.engine = engine
        self.models_dir = models_dir
        self._lock = Lock()  # one forecast at a time
        self._version: tuple | None = None
        self._loaded: tuple | None = None

    def run(
        self,
        scope: Scope,
        start: date | None,
        end: date,
        group_by: list[Group] | None = None,
        order: Order | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Forecast the days from `start` to `end`. Without `start`, from the day after the sales
        end."""
        from inventory_agent.forecast import model
        from inventory_agent.forecast.features import MAX_DAYS_AHEAD

        check_dates(start, end)
        stores, families = resolve(self.engine, scope)
        with self._lock:
            trained, info, data = self._load()
            last_sale = data.sales.index[-1]
            first = last_sale + pd.Timedelta(days=1)
            furthest = last_sale + pd.Timedelta(days=MAX_DAYS_AHEAD)
            begin, finish = pd.Timestamp(start or first), pd.Timestamp(end)
            if begin < first or not first <= finish <= furthest:
                raise ValueError(
                    f"A forecast can cover {first:%Y-%m-%d} to {furthest:%Y-%m-%d}, because sales "
                    f"are known up to {last_sale:%Y-%m-%d} and the model looks at most "
                    f"{MAX_DAYS_AHEAD} days ahead. For earlier days, use the real sales."
                )
            wide = model.predict(trained, data, (finish - last_sale).days).loc[begin:]
        columns = wide.columns
        wide = wide.loc[
            :,
            columns.get_level_values("store_nbr").isin(stores["store"])
            & columns.get_level_values("family").isin(families),
        ]
        rows = (
            wide.melt(ignore_index=False, value_name="sales")
            .reset_index()
            .rename(columns={"store_nbr": "store"})
        )
        run_id = self._save(info.model_id, last_sale, rows)
        return {
            "forecast_id": run_id,
            "model": info.model_id,
            "sales_known_up_to": f"{last_sale:%Y-%m-%d}",
            "first_day": f"{begin:%Y-%m-%d}",
            "last_day": f"{finish:%Y-%m-%d}",
            "usual_error": usual_error(info.errors, (finish - last_sale).days),
            **add_up(rows, wide.index, stores, group_by or [], order, limit),
        }

    def accuracy(self) -> dict[str, Any]:
        from inventory_agent.forecast import model

        _, info = model.load_latest(self.models_dir)
        return {
            "model": info.model_id,
            "trained_on_sales_up_to": info.data_until,
            "how_measured": (
                "Forecasts made from six past days, compared with what then sold. Errors are the "
                "average miss as a percentage of sales, for one product family in one store."
            ),
            "errors": [
                {
                    "days_ahead": f"first {row['days']}",
                    **{
                        f"{label}_{kind}": round(100 * row[f"{column}_{method}"], 1)
                        for method, label in (
                            ("model", "model"),
                            ("last_week", "same_as_last_week"),
                            ("four_weeks", "average_of_last_four_weeks"),
                        )
                        for column, kind in (
                            ("daily", "percent_off_on_a_single_day"),
                            ("total", "percent_off_on_the_period_total"),
                        )
                    },
                }
                for row in info.errors
            ],
        }

    def _load(self) -> tuple:
        from inventory_agent.forecast import model
        from inventory_agent.forecast.data import read_data
        from inventory_agent.forecast.features import DAYS_NEEDED

        with self.engine.connect() as connection:
            batch = connection.execute(select(func.max(tables.ingest_batches.c.batch_id))).scalar()
        saved = sorted(self.models_dir.glob("store-sales-*/info.json"))
        version = (batch, saved[-1] if saved else None)
        if self._loaded is None or version != self._version:
            trained, info = model.load_latest(self.models_dir)
            self._loaded = (trained, info, read_data(self.engine, DAYS_NEEDED))
            self._version = version
        return self._loaded

    def _save(self, model_id: str, last_sale: pd.Timestamp, rows: pd.DataFrame) -> int:
        runs, values = tables.forecast_runs, tables.forecast_values
        with self.engine.begin() as connection:
            run_id = connection.execute(
                runs.insert().values(
                    model_id=model_id,
                    sales_known_up_to=last_sale.date(),
                    first_day=rows["date"].min().date(),
                    last_day=rows["date"].max().date(),
                )
            ).inserted_primary_key[0]
            # In key order, which InnoDB writes fastest.
            ordered = rows.sort_values(["store", "family", "date"])
            records = zip(
                ordered["store"].tolist(),
                ordered["family"].tolist(),
                ordered["date"].dt.date.tolist(),
                ordered["sales"].round(3).tolist(),
                strict=True,
            )
            connection.execute(
                values.insert(),
                [
                    {
                        "run_id": run_id,
                        "store_nbr": store,
                        "family": family,
                        "date": day,
                        "sales": n,
                    }
                    for store, family, day, n in records
                ],
            )
        return run_id


def usual_error(errors: list[dict], days_ahead: int) -> dict[str, Any]:
    """The tested error for the shortest test that reaches as far as this forecast."""
    tested = sorted(errors, key=lambda row: row["days"])
    row = next((row for row in tested if row["days"] >= days_ahead), tested[-1])
    return {
        "measured_over_days": row["days"],
        "percent_off_on_a_single_day": round(100 * row["daily_model"], 1),
        "percent_off_on_the_period_total": round(100 * row["total_model"], 1),
        "applies_to": "one product family in one store; larger groups are usually closer",
    }
