"""Settings, read from environment variables or a .env file in the current folder."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INVENTORY_", env_file=".env", extra="ignore")

    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str
    db_password: SecretStr
    db_name: str = "FMCG_DB"

    sales_file: Path = Path("data/FMCG_2022_2024.csv")
    models_dir: Path = Path("models")
    max_rejected_share: float = Field(default=0.02, ge=0, le=1)

    @property
    def db_url(self) -> URL:
        # URL.create escapes special characters in the password.
        return URL.create(
            "mysql+pymysql",
            username=self.db_user,
            password=self.db_password.get_secret_value(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
            query={"charset": "utf8mb4"},
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
