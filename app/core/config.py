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

    # Provider configuration (optional for startup; never hardcoded)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-pro"
    gemini_timeout_seconds: float = Field(default=30.0, gt=0)
    gemini_max_retries: int = Field(default=2, ge=0, le=5)
    gemini_retry_base_delay_seconds: float = Field(default=0.5, gt=0)
    gemini_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4.1"
    openai_timeout_seconds: float = Field(default=30.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=5)
    openai_retry_base_delay_seconds: float = Field(default=0.5, gt=0)
    openai_temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    # Reasoning defaults (Phase 3 / Stage C4.1 / Stage C4.2)
    reasoning_prompt_version: str = "1.0.0"
    reasoning_max_context_bytes: int = Field(default=65_536, gt=0)
    reasoning_max_provider_input_bytes: int = Field(default=98_304, gt=0)

    # Extraction / image processing defaults (Phase 2)
    extraction_max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    extraction_max_image_width: int = Field(default=4096, ge=64)
    extraction_max_image_height: int = Field(default=4096, ge=64)
    extraction_min_image_dimension: int = Field(default=32, ge=1)
    extraction_resize_max_dimension: int = Field(default=2048, ge=256)
    extraction_enable_auto_resize: bool = True
    extraction_enable_conditional_reextraction: bool = False
    extraction_prompt_version: str = "1.0.0"

    # Multi-question orchestration defaults
    solve_max_concurrency: int = Field(default=3, ge=1, le=10)

    # Verification worker defaults (Stage B3.1)
    # Note: On Windows, cold `spawn` + SymPy import can take several seconds per child process.
    verification_worker_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    verification_worker_max_concurrency: int = Field(default=2, ge=1, le=8)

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
    # Optional JSON pricing map (USD per 1M tokens) keyed by '<provider>:<model>'
    # Example: {"openai:gpt-4.1": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 8.0}}
    model_pricing_json: str | None = None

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
