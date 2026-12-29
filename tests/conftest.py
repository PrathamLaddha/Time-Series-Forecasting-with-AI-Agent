"""Shared fixtures. All data here is made up; it is not the real sales file."""

import itertools
import os

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from inventory_agent.config import Settings
from inventory_agent.db import upgrade

LEVELS = {"A": 100, "B": 200, "C": 150}


@pytest.fixture
def raw() -> pd.DataFrame:
    """Two products, three days, two regions and two channels: 24 rows of text."""
    rows = [
        {
            "date": day,
            "sku": sku,
            "brand": f"{sku[:2]}Brand",
            "segment": "Seg1",
            "category": "Milk" if sku.startswith("MI") else "Yogurt",
            "channel": channel,
            "region": region,
            "pack_type": "Single",
            "price_unit": "2.38",
            "promotion_flag": "0",
            "delivery_days": "3",
            "stock_available": "100",
            "delivered_qty": "20",
            "units_sold": "5",
        }
        for day, sku, region, channel in itertools.product(
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            ["MI-001", "YO-002"],
            ["North", "South"],
            ["Retail", "Discount"],
        )
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def write_csv(tmp_path):
    def write(frame: pd.DataFrame, name: str = "sales.csv"):
        path = tmp_path / name
        frame.to_csv(path, index=False)
        return path

    return write


@pytest.fixture
def engine():
    """An empty MySQL database. It is dropped first, so its name must end in _test."""
    name = os.environ.get("INVENTORY_TEST_DB_NAME")
    if not name:
        pytest.skip("set INVENTORY_TEST_DB_NAME to run the MySQL tests")
    assert name.endswith("_test"), "INVENTORY_TEST_DB_NAME must end in _test"
    url = Settings(db_name=name).db_url
    server = create_engine(url.set(database=""))
    with server.begin() as connection:
        connection.execute(text(f"DROP DATABASE IF EXISTS `{name}`"))
        connection.execute(text(f"CREATE DATABASE `{name}`"))
    server.dispose()
    engine = create_engine(url)
    upgrade(engine)
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def history() -> pd.DataFrame:
    """Two and a half years of made-up sales: a yearly season plus noise. C launches late."""
    days = pd.date_range("2022-01-01", "2024-06-30", name="date")
    random = np.random.default_rng(0)
    season = 1 + 0.4 * np.sin(2 * np.pi * days.day_of_year / 365.25)
    frame = pd.DataFrame(
        {sku: level * season + random.normal(0, 20, len(days)) for sku, level in LEVELS.items()},
        index=days,
    ).clip(lower=0)
    frame.loc[:"2022-12-31", "C"] = np.nan
    return frame.rename_axis(columns="sku")
