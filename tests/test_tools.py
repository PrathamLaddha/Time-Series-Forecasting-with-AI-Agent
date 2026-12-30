"""The MCP tools, against a real MySQL server with a little made-up data."""

import asyncio
import json
import secrets
from datetime import date

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from inventory_agent import setup
from inventory_agent.api.app import app, get_facade
from inventory_agent.forecast import model
from inventory_agent.ingest.load import load_folder
from inventory_agent.query.clients.base import LLMClient, Step, ToolCall
from inventory_agent.query.facade import QueryFacade, log_to
from inventory_agent.query.tool_client import ToolClient
from inventory_agent.services.forecasts import Forecasts
from inventory_agent.services.sql import READABLE
from inventory_agent.tools.server import build_server


class SameEveryDay:
    """Stands in for LightGBM: sales stay at their recent level."""

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.ones(len(rows))


ERRORS = [
    {
        "days": days,
        **{
            f"{kind}_{method}": 0.1
            for kind in ("daily", "total")
            for method in ("model", "last_week", "four_weeks")
        },
    }
    for days in (7, 28, 90)
]


@pytest.fixture
def loaded(engine, folder):
    rows = ["date,store_nbr,family,sales,onpromotion"]
    for day in pd.date_range("2017-06-01", "2017-08-15"):
        for store, dairy, produce in ((1, 10, 5), (2, 30, 0)):
            rows.append(f"{day:%Y-%m-%d},{store},DAIRY,{dairy},1")
            rows.append(f"{day:%Y-%m-%d},{store},PRODUCE,{produce},0")
    (folder / "train.csv").write_text("\n".join(rows) + "\n")
    list(load_folder(engine, folder))
    return engine


@pytest.fixture
def server(loaded, tmp_path, monkeypatch):
    models = tmp_path / "models"
    (models / "store-sales-1").mkdir(parents=True)
    (models / "store-sales-1" / "info.json").write_text("{}")
    info = model.ModelInfo("store-sales-1", "2017-08-16", "2017-08-15", ERRORS)
    monkeypatch.setattr(model, "load_latest", lambda _: (SameEveryDay(), info))
    # The tests' own login reads here. What the real one may do has its own test.
    return build_server(loaded, loaded, Forecasts(loaded, models))


def call(server, name, **arguments):
    async def run():
        async with ToolClient(server) as client:
            return await client.call(ToolCall(name, arguments))

    result = asyncio.run(run())
    return result.text if result.failed else json.loads(result.text)


def test_describe_data_lists_what_there_is(server, loaded):
    result = call(server, "describe_data")
    assert (result["sales_last_day"], result["forecast_last_day"]) == ("2017-08-15", "2017-11-15")
    assert result["families"] == ["DAIRY", "PRODUCE"]
    assert result["stores"][0] == "1: Quito, Pichincha, type D, cluster 13"


def test_the_tables_are_described_as_they_are(loaded):
    found = inspect(loaded)
    for table, description in READABLE.items():
        for column in found.get_columns(table):
            assert column["name"] in description, f"{table}.{column['name']}"


def test_get_sales_totals_and_ranks(server):
    july = {"first_day": "2017-07-01", "last_day": "2017-07-31"}
    result = call(server, "get_sales", **july)
    assert (result["total_sales"], result["days"], result["average_per_day"]) == (1395, 31, 45)
    result = call(server, "get_sales", **july, group_by=["city", "family"], limit=1)
    assert result["rows"] == [
        {
            "city": "Manta",
            "family": "DAIRY",
            "sales": 930,
            "promoted_items": 31,
            "days": 31,
            "average_per_day": 30,
            "percent_of_total": 66.7,
        }
    ]
    assert result["rows_in_all"] == 4


def test_get_sales_splits_by_time_and_averages_over_its_days(server):
    result = call(server, "get_sales", stores=[1], families=["dairy"], group_by=["month"])
    assert [(row["month"], row["sales"], row["days"]) for row in result["rows"]] == [
        ("2017-06", 300, 30),
        ("2017-07", 310, 31),
        ("2017-08", 150, 15),
    ]
    result = call(server, "get_sales", group_by=["weekday"], first_day="2017-08-01")
    assert [row["weekday"] for row in result["rows"]][:2] == ["Monday", "Tuesday"]
    assert {row["average_per_day"] for row in result["rows"]} == {45}
    result = call(server, "get_sales", group_by=["week"], first_day="2017-08-08")
    assert [(row["week"], row["days"]) for row in result["rows"]] == [
        ("2017-08-07", 6),
        ("2017-08-14", 2),
    ]


def test_a_store_that_opened_partway_is_not_the_least_sold(server, loaded):
    with loaded.begin() as connection:
        # Manta opens on 11 August. Its zeros before that day stay, as in the real data.
        connection.execute(
            text("UPDATE sales_daily SET sales = 0 WHERE store_nbr = 2 AND date < '2017-08-11'")
        )
    august = {"first_day": "2017-08-01", "last_day": "2017-08-15", "group_by": ["store"]}
    result = call(server, "get_sales", **august, order="least")
    assert [(row["store"], row["sales"]) for row in result["rows"]] == [(1, 225)]
    assert "first_sale_day" not in result["rows"][0]
    late = result["started_partway"][0]
    assert (late["store"], late["first_sale_day"]) == (2, "2017-08-11")
    assert (late["sales"], late["days"], late["average_per_day"]) == (150, 5, 30)

    ranked = call(server, "get_sales", **august)["rows"]
    assert [(row["store"], row.get("first_sale_day")) for row in ranked] == [
        (1, None),
        (2, "2017-08-11"),
    ]
    # A period before it opened.
    july = {"first_day": "2017-07-01", "last_day": "2017-07-31", "group_by": ["store"]}
    late = call(server, "get_sales", **july, order="least")["started_partway"][0]
    assert (late["sales"], late["days"], late["average_per_day"]) == (0, 0, 0)
    # A family that a store never sold.
    never = {"stores": [2], "families": ["PRODUCE"], "group_by": ["store"]}
    assert call(server, "get_sales", **never)["rows"][0]["first_sale_day"] == "never"


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"families": ["DIARY"]}, "There is no product family 'DIARY'. Try: DAIRY"),
        ({"stores": [7]}, "There is no store 7"),
        ({"stores": [1], "cities": ["Manta"]}, "No store matches"),
        ({"first_day": "2020-01-01"}, "Sales run from 2017-06-01 to 2017-08-15"),
        ({"first_day": "2017-08-02", "last_day": "2017-08-01"}, "after the last day"),
        ({"group_by": ["planet"]}, "group_by"),
    ],
)
def test_get_sales_explains_what_is_wrong(server, arguments, message):
    assert message in call(server, "get_sales", **arguments)


def test_forecast_covers_only_what_was_asked_and_is_saved(server, loaded):
    result = call(
        server,
        "run_forecast",
        first_day="2017-09-01",
        last_day="2017-09-30",
        cities=["Manta"],
        group_by=["family"],
    )
    # The model says 1 x (level + 0.1), and the average of the last four weeks is the level.
    assert result["rows"][0]["family"] == "DAIRY"
    assert result["rows"][0]["sales"] == pytest.approx(30 * 30.05)
    assert result["days"] == 30
    assert result["usual_error"]["measured_over_days"] == 90
    with loaded.connect() as connection:
        saved = connection.execute(
            text(
                "SELECT COUNT(*), MIN(date), MAX(date), SUM(sales) FROM forecast_values "
                "JOIN forecast_runs USING (run_id) "
                "WHERE run_id = :run AND model_id = 'store-sales-1'"
            ),
            {"run": result["forecast_id"]},
        ).one()
    assert saved == (60, date(2017, 9, 1), date(2017, 9, 30), pytest.approx(result["total_sales"]))


@pytest.mark.parametrize("last_day", ["2017-11-16", "2017-08-10"])
def test_forecast_says_how_far_it_can_go(server, last_day):
    message = call(server, "run_forecast", last_day=last_day)
    assert "can cover 2017-08-16 to 2017-11-15" in message


def test_accuracy_reports_percentages(server):
    first = call(server, "get_accuracy")["errors"][0]
    assert first["days_ahead"] == "first 7"
    assert first["model_percent_off_on_a_single_day"] == 10


def test_run_sql_limits_rows_and_keeps_percent_signs(server):
    result = call(server, "run_sql", query="SELECT * FROM v_sales;")
    assert (len(result["rows"]), result["more_rows"]) == (200, True)
    query = "SELECT date, sales FROM v_sales WHERE family LIKE 'DAI%' AND store_nbr = 1 LIMIT 1"
    result = call(server, "run_sql", query=query)
    assert result == {
        "columns": ["date", "sales"],
        "rows": [["2017-06-01", 10]],
        "more_rows": False,
    }
    # The row limit must not stay behind for whoever uses the connection next.
    assert call(server, "get_sales")["days"] == 76


@pytest.mark.parametrize(
    ("query", "message"),
    [
        ("DELETE FROM stores", "Only one SELECT"),
        ("SELECT /*+ MAX_EXECUTION_TIME(0) */ 1", "not allowed"),
        ("SELECT 1; DROP TABLE stores", "MySQL refused"),
        ("SELECT nothing FROM stores", "Unknown column 'nothing'"),
    ],
)
def test_run_sql_refuses(server, query, message):
    assert message in call(server, "run_sql", query=query)


def test_run_sql_is_left_out_without_its_login(loaded, tmp_path):
    async def names():
        async with ToolClient(build_server(loaded, None, Forecasts(loaded, tmp_path))) as client:
            return {tool.name for tool in await client.list()}

    assert asyncio.run(names()) == {"describe_data", "get_sales", "run_forecast", "get_accuracy"}


def test_the_read_only_login_can_only_read_the_listed_tables(loaded, monkeypatch):
    from inventory_agent.config import Settings

    settings = Settings(db_name=loaded.url.database)
    if settings.db_user != "root":
        pytest.skip("making a login needs INVENTORY_DB_USER=root")
    monkeypatch.setattr(setup, "READER", f"reader_{secrets.token_hex(4)}")
    password = setup.add_reader(loaded, settings, settings.db_password.get_secret_value())
    reader = create_engine(loaded.url.set(username=setup.READER, password=password))
    try:
        with reader.connect() as connection:
            for table in READABLE:
                connection.execute(text(f"SELECT * FROM {table} LIMIT 1"))
            for refused in (
                "SELECT * FROM question_log",
                "DELETE FROM stores",
                "UPDATE stores SET city = 'x'",
                "SELECT * FROM stores INTO OUTFILE '/tmp/stolen'",
            ):
                with pytest.raises(Exception, match="denied"):
                    connection.execute(text(refused))
    finally:
        reader.dispose()
        with loaded.connect() as connection:
            host = connection.execute(text("SELECT CURRENT_USER()")).scalar_one().split("@")[1]
            connection.exec_driver_sql(
                f"DROP USER '{setup.READER}'@'{host}'", execution_options={"no_parameters": True}
            )


def test_api_answers_a_question_and_logs_it(server, loaded):
    class OneCall(LLMClient):
        model = "script"

        async def next_step(self, instructions, conversation, tools):
            if len(conversation) == 1:
                return Step("", [ToolCall("get_sales", {"stores": [1]})])
            return Step(f"{json.loads(conversation[-1][0].text)['total_sales']:.0f} units.")

    app.dependency_overrides[get_facade] = lambda: QueryFacade(
        OneCall(), server, log=log_to(loaded)
    )
    try:
        body = TestClient(app).post("/api/ask", json={"question": "Sales of store 1?"}).json()
    finally:
        app.dependency_overrides.clear()
    assert body["answer"] == "1140 units."
    assert body["tool_calls"][0]["tool"] == "get_sales"
    with loaded.connect() as connection:
        row = connection.execute(text("SELECT question, answer, status FROM question_log")).one()
    assert row == ("Sales of store 1?", "1140 units.", "answered")
