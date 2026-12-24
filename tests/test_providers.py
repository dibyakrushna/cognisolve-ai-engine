"""Tests verifying abstract provider interfaces cannot be instantiated directly."""

import pytest

from app.providers import (
    GeminiProvider,
    OpenAIProvider,
    ProviderHealth,
    ProviderRequest,
    ProviderResponse,
)


def test_abstract_providers_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        GeminiProvider()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        OpenAIProvider()  # type: ignore[abstract]


def test_provider_contracts_with_minimal_subclasses() -> None:
    class DummyGemini(GeminiProvider):
        async def health_check(self) -> ProviderHealth:
            return ProviderHealth(provider_name=self.provider_name, configured=False)

        async def extract_question(self, *, image_bytes: bytes, mime_type: str, prompt=None, metadata=None):
            return ProviderResponse(
                provider_name=self.provider_name,
                model="test-model",
                content="extracted",
            )

        async def close(self) -> None:
            return None

    class DummyOpenAI(OpenAIProvider):
        async def health_check(self) -> ProviderHealth:
            return ProviderHealth(provider_name=self.provider_name, configured=False)

        async def reason(self, request: ProviderRequest) -> ProviderResponse:
            return ProviderResponse(
                provider_name=self.provider_name,
                model=request.model,
                content="reasoned",
            )

        async def close(self) -> None:
            return None

    assert DummyGemini().provider_name == "gemini"
    assert DummyOpenAI().provider_name == "openai"
