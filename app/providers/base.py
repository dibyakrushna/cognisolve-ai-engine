"""Vendor-agnostic abstract async interfaces for AI providers."""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class ProviderHealth(BaseModel):
    """Lightweight provider readiness/configuration status."""

    provider_name: str
    configured: bool
    model: str | None = None
    detail: str | None = None


class ProviderRequest(BaseModel):
    """Minimal provider-agnostic request envelope for future pipeline stages."""

    model: str
    prompt: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ProviderResponse(BaseModel):
    """Minimal provider-agnostic response envelope for future pipeline stages."""

    provider_name: str
    model: str
    content: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    retry_count: int = Field(default=0, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseAIProvider(ABC):
    """Base asynchronous contract shared by all external AI providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return stable provider identifier (e.g., 'gemini', 'openai')."""

    @abstractmethod
    async def health_check(self) -> ProviderHealth:
        """Inspect provider readiness without mutating external state."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying HTTP or SDK resources gracefully."""


class VisionExtractionProvider(BaseAIProvider):
    """Abstract async contract for screenshot/OCR question extraction providers."""

    @abstractmethod
    async def extract_question(
        self,
        *,
        image_bytes: bytes,
        mime_type: str,
        prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        """Extract structured question content from a screenshot image."""


class ReasoningProvider(BaseAIProvider):
    """Abstract async contract for mathematical and MCQ reasoning providers."""

    @abstractmethod
    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        """Generate structured reasoning output for an extracted question."""
