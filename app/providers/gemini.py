"""Abstract interface placeholder for Google Gemini vision/extraction provider.

Vendor SDK imports (e.g., google-genai) must remain isolated inside future
concrete adapters and must never leak into core application modules.
"""

from abc import ABC

from app.providers.base import VisionExtractionProvider


class GeminiProvider(VisionExtractionProvider, ABC):
    """Abstract base class for future Google Gemini extraction adapters."""

    @property
    def provider_name(self) -> str:
        return "gemini"
