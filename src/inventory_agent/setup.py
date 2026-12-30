"""`inventory-agent setup`: the two things the query engine needs, in one go."""

import os
import re
import secrets
from getpass import getpass
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError

from inventory_agent.config import Settings
from inventory_agent.db import upgrade
from inventory_agent.services.sql import READABLE

READER = "inventory_reader"


def run(engine: Engine, settings: Settings, env_file: Path = Path(".env")) -> int:
    upgrade(engine)
    print("Nothing shows while you type or paste. Press Enter alone to skip a step.\n")
    key = getpass("1. Gemini API key (https://aistudio.google.com/apikey): ").strip()
    if key:
        write_env(env_file, {"INVENTORY_GEMINI_API_KEY": key})
        print("   Saved.")
    root = getpass("2. MySQL root password, used once to add a read-only login: ")
    if root:
        try:
            password = add_reader(engine, settings, root)
        except OperationalError as error:
            print(f"   MySQL refused: {error.orig.args[-1]}. Run setup again to retry.")
            return 1
        write_env(
            env_file,
            {"INVENTORY_DB_READER_USER": READER, "INVENTORY_DB_READER_PASSWORD": password},
        )
        print("   Added. The root password was not saved.")
    print('\nTry it: inventory-agent ask "Which 5 families sold most in 2016?"')
    return 0


def add_reader(engine: Engine, settings: Settings, root_password: str) -> str:
    """Create the login, or give it a new password. It can read the listed tables, no more."""
    with engine.connect() as connection:
        host = connection.execute(text("SELECT CURRENT_USER()")).scalar_one().rpartition("@")[2]
    user = f"'{READER}'@'{host}'"
    password = secrets.token_urlsafe(24)
    admin = create_engine(settings.db_url.set(username="root", password=root_password))
    try:
        with admin.connect() as connection:
            for statement in (
                f"CREATE USER IF NOT EXISTS {user}",
                f"ALTER USER {user} IDENTIFIED BY '{password}'",
                f"REVOKE ALL PRIVILEGES, GRANT OPTION FROM {user}",
                *(f"GRANT SELECT ON `{settings.db_name}`.`{t}` TO {user}" for t in READABLE),
            ):
                connection.exec_driver_sql(statement, execution_options={"no_parameters": True})
    finally:
        admin.dispose()
    return password


def write_env(path: Path, values: dict[str, str]) -> None:
    """Set these lines and leave the others as they are."""
    content = path.read_text() if path.exists() else ""
    for name, value in values.items():
        line = f"{name}={value}"
        content, found = re.subn(rf"(?m)^{name}=.*$", lambda _, line=line: line, content)
        if not found:
            content += ("" if not content or content.endswith("\n") else "\n") + line + "\n"
    if not path.exists():
        path.touch(mode=0o600)
    path.write_text(content)
    os.chmod(path, 0o600)
