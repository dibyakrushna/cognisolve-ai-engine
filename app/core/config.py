"""Centralized environment-based configuration using pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = Field(default="cognisolve-ai-engine", min_length=1)
    app_version: str = Field(default="0.1.0", min_length=1)
    environment: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    # HTTP / Server
    request_timeout_seconds: float = Field(default=30.0, gt=0)
    correlation_id_header: str = Field(default="X-Correlation-ID", min_length=1)

    # Provider placeholders (optional in Phase 1; never hardcoded)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-pro"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4.1"

    # Evaluation defaults
    evaluation_enabled: bool = False
    evaluation_mode: Literal["offline", "runtime"] = "offline"
    evaluation_default_threshold: float = Field(default=0.8, ge=0.0, le=1.0)

    # Governance defaults
    governance_enabled: bool = True
    governance_default_decision_on_error: Literal["PASS", "REVIEW", "BLOCK"] = "REVIEW"
    governance_min_pass_score: float = Field(default=0.85, ge=0.0, le=1.0)
    governance_min_review_score: float = Field(default=0.60, ge=0.0, le=1.0)

    # Observability / Langfuse (optional; never required for startup)
    langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "Settings":
        if self.governance_min_review_score > self.governance_min_pass_score:
            raise ValueError(
                "governance_min_review_score cannot exceed governance_min_pass_score."
            )
        return self

    @property
    def has_gemini_key(self) -> bool:
        """Return True when a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @property
    def has_openai_key(self) -> bool:
        """Return True when a non-empty OpenAI API key is configured."""
        return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())

    @property
    def has_langfuse_credentials(self) -> bool:
        """Return True when both Langfuse keys are configured."""
        has_public = bool(
            self.langfuse_public_key and self.langfuse_public_key.get_secret_value().strip()
        )
        has_secret = bool(
            self.langfuse_secret_key and self.langfuse_secret_key.get_secret_value().strip()
        )
        return has_public and has_secret


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
