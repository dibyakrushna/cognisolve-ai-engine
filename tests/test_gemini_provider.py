"""Unit tests for GoogleGenAIGeminiProvider using mocked SDK clients."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import (
    ProviderAuthError,
    ProviderExecutionError,
    ProviderNotConfiguredError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from app.providers.gemini import GoogleGenAIGeminiProvider


def _mock_client(side_effect=None, return_value=None):
    generate = AsyncMock(side_effect=side_effect, return_value=return_value)
    return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))


def _fake_types_patch(monkeypatch):
    class FakePart:
        @staticmethod
        def from_bytes(*, data: bytes, mime_type: str):
            return {"data_len": len(data), "mime_type": mime_type}

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    import sys
    import types as pytypes

    fake_genai_types = pytypes.ModuleType("google.genai.types")
    fake_genai_types.Part = FakePart
    fake_genai_types.GenerateContentConfig = FakeConfig
    fake_genai = pytypes.ModuleType("google.genai")
    fake_genai.types = fake_genai_types
    fake_google = pytypes.ModuleType("google")
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_genai_types)


async def test_unconfigured_provider_raises_not_configured(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)
    provider = GoogleGenAIGeminiProvider(api_key=None)
    with pytest.raises(ProviderNotConfiguredError):
        await provider.extract_question(image_bytes=b"img", mime_type="image/png")


async def test_token_usage_mapping_from_provider_metadata(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)
    raw = SimpleNamespace(
        text='{"question_text": "What is 2+2?"}',
        usage_metadata=SimpleNamespace(
            prompt_token_count=150,
            candidates_token_count=45,
            total_token_count=195,
        ),
    )
    client = _mock_client(return_value=raw)
    provider = GoogleGenAIGeminiProvider(api_key="test-key", client=client)

    resp = await provider.extract_question(image_bytes=b"abc", mime_type="image/png", prompt="go")
    assert resp.input_tokens == 150
    assert resp.output_tokens == 45
    assert resp.total_tokens == 195
    assert resp.retry_count == 0
    assert resp.latency_ms is not None


async def test_missing_token_metadata_remains_none_never_fabricated(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)
    raw = SimpleNamespace(text='{"question_text": "What is 2+2?"}', usage_metadata=None)
    client = _mock_client(return_value=raw)
    provider = GoogleGenAIGeminiProvider(api_key="test-key", client=client)

    resp = await provider.extract_question(image_bytes=b"abc", mime_type="image/png")
    assert resp.input_tokens is None
    assert resp.output_tokens is None
    assert resp.total_tokens is None


async def test_transient_error_retries_and_succeeds(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)

    class TempError(Exception):
        code = 503

    ok_resp = SimpleNamespace(text='{"question_text": "x=1"}', usage_metadata=None)
    client = _mock_client(side_effect=[TempError("unavailable"), ok_resp])
    provider = GoogleGenAIGeminiProvider(
        api_key="test-key",
        max_retries=2,
        retry_base_delay_seconds=0.001,
        client=client,
    )

    resp = await provider.extract_question(image_bytes=b"abc", mime_type="image/png")
    assert resp.retry_count == 1
    assert client.aio.models.generate_content.await_count == 2


async def test_auth_error_is_never_retried(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)

    class AuthErr(Exception):
        code = 403

    client = _mock_client(side_effect=AuthErr("PERMISSION_DENIED"))
    provider = GoogleGenAIGeminiProvider(
        api_key="bad-key",
        max_retries=3,
        retry_base_delay_seconds=0.001,
        client=client,
    )

    with pytest.raises(ProviderAuthError):
        await provider.extract_question(image_bytes=b"abc", mime_type="image/png")
    assert client.aio.models.generate_content.await_count == 1


async def test_timeout_exhausts_retries_and_raises_provider_timeout(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)

    async def slow_call(**kwargs):
        await asyncio.sleep(0.2)

    client = _mock_client(side_effect=slow_call)
    provider = GoogleGenAIGeminiProvider(
        api_key="test-key",
        timeout_seconds=0.02,
        max_retries=1,
        retry_base_delay_seconds=0.001,
        client=client,
    )

    with pytest.raises(ProviderTimeoutError):
        await provider.extract_question(image_bytes=b"abc", mime_type="image/png")
    assert client.aio.models.generate_content.await_count == 2


async def test_empty_response_raises_invalid_response(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)
    raw = SimpleNamespace(text="   ", candidates=[], usage_metadata=None)
    client = _mock_client(return_value=raw)
    provider = GoogleGenAIGeminiProvider(api_key="test-key", client=client)

    with pytest.raises(ProviderResponseError):
        await provider.extract_question(image_bytes=b"abc", mime_type="image/png")


async def test_permanent_bad_request_is_not_retried(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)

    class BadReq(Exception):
        code = 400

    client = _mock_client(side_effect=BadReq("INVALID_ARGUMENT"))
    provider = GoogleGenAIGeminiProvider(
        api_key="test-key",
        max_retries=3,
        retry_base_delay_seconds=0.001,
        client=client,
    )

    with pytest.raises(ProviderExecutionError):
        await provider.extract_question(image_bytes=b"abc", mime_type="image/png")
    assert client.aio.models.generate_content.await_count == 1


async def test_non_transient_message_mentioning_internal_is_not_retried(monkeypatch) -> None:
    _fake_types_patch(monkeypatch)

    class CustomValidationErr(Exception):
        pass

    client = _mock_client(side_effect=CustomValidationErr("invalid internal schema field"))
    provider = GoogleGenAIGeminiProvider(
        api_key="test-key",
        max_retries=3,
        retry_base_delay_seconds=0.001,
        client=client,
    )

    with pytest.raises(ProviderExecutionError):
        await provider.extract_question(image_bytes=b"abc", mime_type="image/png")
    assert client.aio.models.generate_content.await_count == 1
