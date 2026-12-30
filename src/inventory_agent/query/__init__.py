"""The query engine: answers questions in plain language."""

from sqlalchemy import Engine

from inventory_agent.config import Settings


def build_facade(engine: Engine, settings: Settings):
    """Everything the engine needs, put together from the settings."""
    from inventory_agent.query.clients.factory import LLMClientFactory
    from inventory_agent.query.facade import QueryFacade, log_to
    from inventory_agent.tools.server import server_from_settings

    return QueryFacade(
        LLMClientFactory.get_client(settings),
        server_from_settings(settings),
        settings.max_tool_calls,
        log_to(engine),
    )
