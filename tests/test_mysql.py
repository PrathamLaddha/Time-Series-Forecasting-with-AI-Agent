"""Tests that need a real MySQL server."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from inventory_agent import cli
from inventory_agent.api.app import app, get_engine
from inventory_agent.config import get_settings
from inventory_agent.db import tables, upgrade
from inventory_agent.forecast.data import read_data
from inventory_agent.ingest.load import TooManyRejected, load_folder


def count(engine, table):
    with engine.connect() as connection:
        return connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()


@pytest.fixture
def client(engine):
    app.dependency_overrides[get_engine] = lambda: engine
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_migration_can_run_again_and_matches_the_tables(engine):
    upgrade(engine)
    found = inspect(engine)
    for table in tables.metadata.sorted_tables:
        columns = {column["name"] for column in found.get_columns(table.name)}
        assert columns == {column.name for column in table.columns}
        key = found.get_pk_constraint(table.name)["constrained_columns"]
        assert key == [column.name for column in table.primary_key]


def test_load_fills_every_table_and_reload_changes_nothing(engine, folder):
    first = list(load_folder(engine, folder))
    assert [result.rows_loaded for result in first] == [2, 8, 1, 1, 2, 2]
    again = list(load_folder(engine, folder))
    assert all(result.already_loaded for result in again)
    assert count(engine, "v_sales") == count(engine, "sales_daily") == 8
    assert count(engine, "holidays") == count(engine, "oil_prices") == 2
    assert count(engine, "ingest_batches") == 6


def test_later_file_corrects_and_adds_without_dropping(engine, folder):
    list(load_folder(engine, folder))
    (folder / "train.csv").write_text(
        "date,store_nbr,family,sales,onpromotion\n2017-08-15,1,DAIRY,12,2\n2017-08-16,1,DAIRY,9,0\n"
    )
    list(load_folder(engine, folder))
    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT sales FROM v_sales WHERE store_nbr = 1 AND family = 'DAIRY' ORDER BY date")
        )
        assert [sales for (sales,) in rows] == [10, 12, 9]
    assert count(engine, "sales_daily") == 9


def test_too_many_bad_rows_loads_nothing_from_that_file(engine, folder):
    path = folder / "train.csv"
    path.write_text(path.read_text().replace("2.656", "?"))
    with pytest.raises(TooManyRejected, match="1 of 8 rows"):
        list(load_folder(engine, folder))
    assert count(engine, "stores") == 2
    assert count(engine, "sales_daily") == 0
    assert "bad sales" in (folder / "train.rejected.csv").read_text()
    assert list(load_folder(engine, folder, max_rejected_share=0.2))[1].rows_loaded == 7


def test_api_filters_and_says_when_there_is_more(client, engine, folder):
    list(load_folder(engine, folder))
    query = {"store": 1, "family": "DAIRY", "start": "2017-08-15", "end": "2017-08-15"}
    assert client.get("/api/sales", params=query).json() == {
        "status": "success",
        "count": 1,
        "more": False,
        "data": [
            {
                "date": "2017-08-15",
                "store_nbr": 1,
                "city": "Quito",
                "family": "DAIRY",
                "sales": 11,
                "onpromotion": 2,
            }
        ],
    }
    body = client.get("/api/sales", params={"limit": 3}).json()
    assert (body["count"], body["more"]) == (3, True)
    assert client.get("/api/sales", params={"store": 99}).json()["status"] == "not_found"


def test_api_hides_database_errors(client):
    app.dependency_overrides[get_engine] = lambda: create_engine(
        "mysql+pymysql://someone:secret@127.0.0.1:1/x"
    )
    response = client.get("/api/sales")
    assert response.status_code == 500
    assert "someone" not in response.text and "secret" not in response.text


@pytest.fixture
def command(engine, monkeypatch):
    """Run the real command against the test database."""
    monkeypatch.setenv("INVENTORY_DB_NAME", engine.url.database)
    get_settings.cache_clear()
    yield cli.main
    get_settings.cache_clear()


def test_command_reports_missing_files(command, folder, capsys):
    (folder / "oil.csv").unlink()
    assert command(["load", str(folder)]) == 0
    assert "Skipped" in capsys.readouterr().out
    (folder / "train.csv").unlink()
    assert command(["load", str(folder)]) == 1
    assert "train.csv. Nothing was loaded" in capsys.readouterr().err


def test_command_names_the_problem_when_a_store_is_unknown(command, folder, capsys):
    (folder / "stores.csv").write_text(
        "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,D,13\n"
    )
    assert command(["load", str(folder)]) == 1
    assert "not in stores.csv" in capsys.readouterr().err


def test_command_explains_a_database_from_an_earlier_version(command, engine, capsys):
    with engine.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = '0001'"))
    assert command(["migrate"]) == 1
    assert "earlier version" in capsys.readouterr().err


def test_forecast_reads_sales_and_planned_promotions(engine, folder):
    list(load_folder(engine, folder))
    data = read_data(engine)
    assert data.sales.loc["2017-08-15", (1, "DAIRY")] == 11
    assert data.promotions.loc["2017-08-16", (1, "DAIRY")] == 5
    assert len(data.sales) == 2 and len(data.promotions) == 3
    assert len(read_data(engine, last_days=1).sales) == 1


def test_train_and_forecast_explain_what_is_missing(
    command, engine, folder, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("INVENTORY_MODELS_DIR", str(tmp_path / "models"))
    assert command(["forecast", "--days", "7"]) == 1
    assert "Run `inventory-agent train` first" in capsys.readouterr().err
    assert command(["train"]) == 1
    assert "Run `inventory-agent load`" in capsys.readouterr().err
    list(load_folder(engine, folder))
    assert command(["train"]) == 1
    assert "three and a half years" in capsys.readouterr().err
