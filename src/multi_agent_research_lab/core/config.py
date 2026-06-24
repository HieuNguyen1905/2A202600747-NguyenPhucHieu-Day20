"""Application configuration.

Keep config small and explicit. Do not read environment variables directly in agents.
"""

from functools import lru_cache
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: Any,
        env_settings: Any,
        dotenv_settings: Any,
        file_secret_settings: Any,
    ) -> tuple[Any, ...]:
        """Prefer this project's `.env` over stale user-level environment variables."""

        return init_settings, dotenv_settings, env_settings, file_secret_settings

    app_env: str = Field(default="local", validation_alias="APP_ENV")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")

    langsmith_api_key: str | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(
        default="multi-agent-research-lab",
        validation_alias="LANGSMITH_PROJECT",
    )

    tavily_api_key: str | None = Field(default=None, validation_alias="TAVILY_API_KEY")

    max_iterations: int = Field(default=6, ge=1, le=20, validation_alias="MAX_ITERATIONS")
    timeout_seconds: int = Field(default=60, ge=5, le=600, validation_alias="TIMEOUT_SECONDS")
    max_retries: int = Field(default=3, ge=1, le=6, validation_alias="MAX_RETRIES")
    input_cost_per_million: float = Field(
        default=0.15,
        ge=0,
        validation_alias="INPUT_COST_PER_MILLION",
    )
    output_cost_per_million: float = Field(
        default=0.60,
        ge=0,
        validation_alias="OUTPUT_COST_PER_MILLION",
    )
    web_search_cost_per_call: float = Field(
        default=0.01,
        ge=0,
        validation_alias="WEB_SEARCH_COST_PER_CALL",
    )
    enable_langsmith: bool = Field(default=True, validation_alias="ENABLE_LANGSMITH")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""

    return Settings()
