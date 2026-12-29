from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine

from inventory_agent.config import Settings, get_settings


def make_engine(settings: Settings | None = None) -> Engine:
    settings = settings or get_settings()
    return create_engine(settings.db_url, pool_pre_ping=True)


def upgrade(engine: Engine, revision: str = "head") -> None:
    """Bring the database tables and views up to date."""
    config = Config()
    config.set_main_option("script_location", "inventory_agent.db:migrations")
    with engine.connect() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, revision)
