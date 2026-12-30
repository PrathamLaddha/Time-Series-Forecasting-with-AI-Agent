"""Settings, read from environment variables or a .env file in the current folder."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INVENTORY_", env_file=".env", extra="ignore")

    db_host: str = "127.0.0.1"
    db_port: int = 3306
    db_user: str
    db_password: SecretStr
    db_name: str = "store_sales"

    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    max_rejected_share: float = Field(default=0.02, ge=0, le=1)

    # The login for run_sql, which can only read. Without it, that tool is left out.
    db_reader_user: str | None = None
    db_reader_password: SecretStr | None = None

    llm_provider: Literal["gemini"] = "gemini"
    llm_model: str | None = None  # default: the one its client names
    gemini_api_key: SecretStr | None = None
    max_tool_calls: int = Field(default=8, ge=1, le=30)

    @field_validator(
        "db_reader_user", "db_reader_password", "llm_model", "gemini_api_key", mode="before"
    )
    @classmethod
    def empty_means_unset(cls, value: Any) -> Any:
        return value or None

    @property
    def db_reader_url(self) -> URL | None:
        if not (self.db_reader_user and self.db_reader_password):
            return None
        return self.db_url.set(
            username=self.db_reader_user, password=self.db_reader_password.get_secret_value()
        )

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
