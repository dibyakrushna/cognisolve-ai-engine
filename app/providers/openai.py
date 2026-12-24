"""Abstract interface placeholder for OpenAI reasoning provider.

Vendor SDK imports (e.g., openai) must remain isolated inside future
concrete adapters and must never leak into core application modules.
"""

from abc import ABC

from app.providers.base import ReasoningProvider


class OpenAIProvider(ReasoningProvider, ABC):
    """Abstract base class for future OpenAI reasoning adapters."""

    @property
    def provider_name(self) -> str:
        return "openai"
