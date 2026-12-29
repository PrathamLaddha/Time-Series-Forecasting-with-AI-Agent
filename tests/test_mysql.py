"""Tests that need a real MySQL server."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from inventory_agent import cli
from inventory_agent.api.app import app, get_engine
from inventory_agent.db import upgrade
from inventory_agent.forecast.history import read_history
from inventory_agent.ingest.load import TooManyRejected, load_file


def count(engine, table):
    with engine.connect() as connection:
        return connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()


@pytest.fixture
def client(engine):
    app.dependency_overrides[get_engine] = lambda: engine
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_migration_can_run_again_and_leaves_other_tables(engine):
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE sales (sku TEXT)"))
    upgrade(engine)
    assert {"sales", "products", "sales_daily", "deliveries"} <= set(
        inspect(engine).get_table_names()
    )


def test_load_fills_every_table_and_reload_changes_nothing(engine, raw, write_csv):
    path = write_csv(raw)
    first = load_file(engine, path)
    assert (first.already_loaded, first.rows_loaded, first.rows_rejected) == (False, 24, 0)
    again = load_file(engine, path)
    assert again.already_loaded and again.batch_id == first.batch_id
    for table in ("sales_daily", "stock_daily", "deliveries", "v_sales"):
        assert count(engine, table) == 24
    assert count(engine, "products") == 2
    assert count(engine, "ingest_batches") == 1


def test_later_file_corrects_and_adds_without_dropping(engine, raw, write_csv):
    load_file(engine, write_csv(raw[raw["date"] <= "2024-01-02"], "first.csv"))
    later = raw[raw["date"] >= "2024-01-02"].assign(units_sold="7")
    load_file(engine, write_csv(later, "second.csv"))
    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT date, SUM(units_sold) FROM sales_daily GROUP BY date ORDER BY date")
        ).all()
    assert [int(units) for _, units in rows] == [40, 56, 56]


def test_too_many_bad_rows_loads_nothing(engine, raw, write_csv):
    raw.loc[0, "units_sold"] = "?"
    path = write_csv(raw)
    with pytest.raises(TooManyRejected):
        load_file(engine, path, max_rejected_share=0.02)
    assert count(engine, "ingest_batches") == count(engine, "sales_daily") == 0
    assert path.with_name("sales.rejected.csv").exists()

    result = load_file(engine, path, max_rejected_share=0.05)
    assert (result.rows_loaded, result.rows_rejected) == (23, 1)


def test_api_returns_product_totals_per_day(client, engine, raw, write_csv):
    load_file(engine, write_csv(raw))
    body = client.get("/api/sales", params={"sku": "MI-001", "date": "2024-01-02"}).json()
    assert body == {
        "status": "success",
        "count": 1,
        "data": [
            {
                "date": "2024-01-02",
                "sku": "MI-001",
                "units_sold": 20,
                "stock_available": 400,
                "delivered_qty": 80,
            }
        ],
    }
    assert client.get("/api/sales").json()["count"] == 6
    assert client.get("/api/sales", params={"sku": "NOPE"}).json()["status"] == "not_found"


def test_api_hides_database_errors(client):
    app.dependency_overrides[get_engine] = lambda: create_engine(
        "mysql+pymysql://someone:secret@127.0.0.1:1/x"
    )
    response = client.get("/api/sales")
    assert response.status_code == 500
    assert "someone" not in response.text and "secret" not in response.text


def test_train_then_forecast_from_the_database(engine, history, raw, write_csv, tmp_path, capsys):
    row = raw.iloc[0].drop(["date", "sku", "units_sold"]).to_dict()
    rows = history.round().melt(ignore_index=False, value_name="units_sold").dropna().reset_index()
    rows = rows.assign(units_sold=rows["units_sold"].astype(int), **row)
    rows.loc[rows["sku"].eq("A") & rows["date"].eq("2024-06-30"), "units_sold"] = -5
    load_file(engine, write_csv(rows))
    stored, categories = read_history(engine)
    assert categories.to_dict() == {"A": "Milk", "B": "Milk", "C": "Milk"}
    assert stored.loc["2024-06-30", "A"] == 0
    assert stored.iloc[:-1].equals(history.round().iloc[:-1])

    assert cli._forecast(engine, tmp_path / "models", 28, None, None) == 1
    assert "Run `inventory-agent train` first" in capsys.readouterr().err
    assert cli._train(engine, tmp_path / "models") == 0
    out = tmp_path / "forecast.csv"
    assert cli._forecast(engine, tmp_path / "models", 28, ["B"], out) == 0
    assert "Units from 2024-07-01 to 2024-07-28" in capsys.readouterr().out
    assert len(out.read_text().splitlines()) == 29
