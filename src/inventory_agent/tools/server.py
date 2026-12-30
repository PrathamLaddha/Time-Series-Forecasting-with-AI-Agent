"""The MCP server. The query engine uses it, and so can any other MCP app.

To add a tool, write the function in `services/` and add it to `build_server`. Its docstring is
what the AI reads to decide when to use it.
"""

import functools
import logging
from collections.abc import Callable
from datetime import date
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from inventory_agent.config import Settings
from inventory_agent.db import make_engine, make_reader_engine
from inventory_agent.services import catalog, sales, sql
from inventory_agent.services.forecasts import Forecasts
from inventory_agent.services.scope import MAX_ROWS, Group, Order, Scope

logger = logging.getLogger(__name__)

Stores = Annotated[list[int] | None, Field(description="Store numbers. Leave out for all.")]
Families = Annotated[
    list[str] | None, Field(description='Product families, such as "DAIRY". Leave out for all.')
]
Cities = Annotated[list[str] | None, Field(description="Only stores in these cities.")]
States = Annotated[list[str] | None, Field(description="Only stores in these states.")]
StoreTypes = Annotated[list[str] | None, Field(description="Only stores of these types, A to E.")]
Clusters = Annotated[list[int] | None, Field(description="Only stores in these clusters.")]
GroupBy = Annotated[
    list[Group] | None,
    Field(
        description="Split the figures by these. Leave out for one total. week is named after its "
        "Monday; weekday compares Mondays, Tuesdays and so on."
    ),
]
Sort = Annotated[
    Order | None,
    Field(description="most or least sales first, or by time. Default: time if split by time."),
]
Limit = Annotated[int, Field(description="The most rows to return.", ge=1, le=MAX_ROWS)]


def build_server(
    engine: Engine, reader: Engine | None, forecasts: Forecasts, name: str = "inventory"
) -> MCPServer:
    """`reader` signs in as a user that can only read. Without it there is no run_sql."""
    # None leaves logging to the program that runs it.
    server = MCPServer(name, log_level=None)

    def tool(function: Callable[..., dict[str, Any]]) -> None:
        server.tool()(_explain_errors(function))

    @tool
    def describe_data() -> dict[str, Any]:
        """What the data covers: its dates, stores and product families, what the figures mean,
        what is missing, and the tables that run_sql can read."""
        return catalog.describe_data(engine, sql_allowed=reader is not None)

    @tool
    def get_sales(
        first_day: Annotated[
            date | None, Field(description="Default: the first in the data.")
        ] = None,
        last_day: Annotated[date | None, Field(description="Included. Default: the last.")] = None,
        stores: Stores = None,
        families: Families = None,
        cities: Cities = None,
        states: States = None,
        store_types: StoreTypes = None,
        clusters: Clusters = None,
        group_by: GroupBy = None,
        order: Sort = None,
        limit: Limit = 50,
    ) -> dict[str, Any]:
        """Past sales in units: totals, daily averages, rankings, shares and trends. Use this
        before run_sql for any question about what was sold."""
        scope = _scope(stores, families, cities, states, store_types, clusters)
        return sales.get_sales(engine, scope, first_day, last_day, group_by, order, limit)

    @tool
    def run_forecast(
        last_day: Annotated[date, Field(description="The last day to forecast. Included.")],
        first_day: Annotated[
            date | None, Field(description="Default: the day after the sales end.")
        ] = None,
        stores: Stores = None,
        families: Families = None,
        cities: Cities = None,
        states: States = None,
        store_types: StoreTypes = None,
        clusters: Clusters = None,
        group_by: GroupBy = None,
        order: Sort = None,
        limit: Limit = 50,
    ) -> dict[str, Any]:
        """Forecast future sales in units, by running the model now for the days asked. Also
        returns how far off such forecasts usually are."""
        scope = _scope(stores, families, cities, states, store_types, clusters)
        return forecasts.run(scope, first_day, last_day, group_by, order, limit)

    @tool
    def get_accuracy() -> dict[str, Any]:
        """How far off the forecasts were when tested on past periods, beside two simple guesses."""
        return forecasts.accuracy()

    if reader is not None:

        @tool
        def run_sql(
            query: Annotated[str, Field(description="One MySQL SELECT statement, no comments.")],
        ) -> dict[str, Any]:
            """Run read-only SQL, for questions the other tools can't answer: holidays,
            promotions, receipts, oil prices, or comparing periods in one calculation.
            describe_data lists the tables."""
            return sql.run_sql(reader, query)

    return server


def server_from_settings(settings: Settings) -> MCPServer:
    engine = make_engine(settings)
    return build_server(
        engine, make_reader_engine(settings), Forecasts(engine, settings.models_dir)
    )


def _scope(stores, families, cities, states, store_types, clusters) -> Scope:
    return Scope(
        stores or [], families or [], cities or [], states or [], store_types or [], clusters or []
    )


def _explain_errors(function: Callable) -> Callable:
    """Pass on errors that the AI can act on. Others go to the log only."""

    @functools.wraps(function)
    def wrapped(**arguments):
        try:
            return function(**arguments)
        except ValueError as error:
            raise ToolError(str(error)) from error
        except SQLAlchemyError as error:
            # The details can name the database user and host.
            logger.error("Database error in %s", function.__name__, exc_info=error)
            raise ToolError("The database request failed. Check that MySQL is running.") from error

    return wrapped
