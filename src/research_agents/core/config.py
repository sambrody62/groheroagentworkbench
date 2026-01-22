"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Supports .env files and environment variable prefixes.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Supabase ---
    supabase_url: str = Field(..., description="Supabase project URL")
    supabase_key: SecretStr = Field(..., description="Supabase anon/service key")

    # --- LLM Providers ---
    openai_api_key: SecretStr | None = Field(None, description="OpenAI API key")
    anthropic_api_key: SecretStr | None = Field(None, description="Anthropic API key")

    # --- Tool APIs ---
    tavily_api_key: SecretStr | None = Field(None, description="Tavily search API key")
    firecrawl_api_key: SecretStr | None = Field(None, description="Firecrawl scraping API key")

    # --- Defaults ---
    default_llm_provider: Literal["openai", "anthropic"] = "openai"
    default_llm_model: str = "gpt-4o"
    default_embedding_model: str = "openai/text-embedding-3-small"

    # --- Execution ---
    max_tool_retries: int = Field(2, ge=0, le=5)
    max_llm_retries: int = Field(3, ge=0, le=10)
    default_timeout_seconds: int = Field(30, ge=5, le=300)

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

    def get_supabase_key(self) -> str:
        """Unwrap the secret Supabase key."""
        return self.supabase_key.get_secret_value()

    def get_openai_key(self) -> str | None:
        """Unwrap the secret OpenAI key if present."""
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None

    def get_anthropic_key(self) -> str | None:
        """Unwrap the secret Anthropic key if present."""
        return self.anthropic_api_key.get_secret_value() if self.anthropic_api_key else None

    def get_tavily_key(self) -> str | None:
        """Unwrap the secret Tavily key if present."""
        return self.tavily_api_key.get_secret_value() if self.tavily_api_key else None

    def get_firecrawl_key(self) -> str | None:
        """Unwrap the secret Firecrawl key if present."""
        return self.firecrawl_api_key.get_secret_value() if self.firecrawl_api_key else None


@lru_cache
def get_settings() -> Settings:
    """
    Get cached settings instance.

    Uses lru_cache for singleton pattern - settings are loaded once
    and reused throughout the application lifecycle.

    Settings are loaded from environment variables via pydantic-settings.
    """
    return Settings()  # type: ignore[call-arg]
