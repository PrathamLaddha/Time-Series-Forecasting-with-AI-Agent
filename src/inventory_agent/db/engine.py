from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine

from inventory_agent.config import Settings, get_settings


def make_engine(settings: Settings | None = None) -> Engine:
    settings = settings or get_settings()
    return create_engine(settings.db_url, pool_pre_ping=True)


def make_reader_engine(settings: Settings | None = None) -> Engine | None:
    """Signs in as the user that can only read. None if it has not been set up."""
    url = (settings or get_settings()).db_reader_url
    # The timeout is for a server that stops answering. run_sql has its own, shorter limit.
    return url and create_engine(url, pool_pre_ping=True, connect_args={"read_timeout": 30})


def upgrade(engine: Engine, revision: str = "head") -> None:
    """Bring the database tables and views up to date."""
    config = Config()
    config.set_main_option("script_location", "inventory_agent.db:migrations")
    with engine.connect() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, revision)
