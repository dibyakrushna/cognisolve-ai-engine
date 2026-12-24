"""Unit tests for OpenAIReasoningProvider using mocked AsyncOpenAI clients."""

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
from app.providers.base import ProviderRequest
from app.providers.openai import OpenAIReasoningProvider


def _mock_client(side_effect=None, return_value=None):
    create = AsyncMock(side_effect=side_effect, return_value=return_value)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def _req() -> ProviderRequest:
    return ProviderRequest(
        model="gpt-4.1",
        prompt="Solve 2x + 3 = 11",
        metadata={"system_prompt": "Return JSON.", "prompt_version": "1.0.0"},
    )


async def test_unconfigured_openai_provider_raises_503_error() -> None:
    provider = OpenAIReasoningProvider(api_key=None)
    with pytest.raises(ProviderNotConfiguredError):
        await provider.reason(_req())


async def test_openai_token_usage_mapping_and_latency() -> None:
    raw = SimpleNamespace(
        model="gpt-4.1",
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"proposed_final_answer": "4"}'))],
        usage=SimpleNamespace(prompt_tokens=180, completion_tokens=65, total_tokens=245),
    )
    provider = OpenAIReasoningProvider(api_key="sk-test", client=_mock_client(return_value=raw))

    resp = await provider.reason(_req())
    assert resp.provider_name == "openai"
    assert resp.model == "gpt-4.1"
    assert resp.input_tokens == 180
    assert resp.output_tokens == 65
    assert resp.total_tokens == 245
    assert resp.retry_count == 0
    assert resp.latency_ms is not None


async def test_openai_missing_usage_remains_none_never_fabricated() -> None:
    raw = SimpleNamespace(
        model="gpt-4.1",
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"proposed_final_answer": "4"}'))],
        usage=None,
    )
    provider = OpenAIReasoningProvider(api_key="sk-test", client=_mock_client(return_value=raw))
    resp = await provider.reason(_req())
    assert resp.input_tokens is None
    assert resp.output_tokens is None
    assert resp.total_tokens is None


async def test_openai_transient_error_retries_and_succeeds() -> None:
    class RateLimitErr(Exception):
        status_code = 429

    ok = SimpleNamespace(
        model="gpt-4.1",
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"proposed_final_answer": "4"}'))],
        usage=None,
    )
    client = _mock_client(side_effect=[RateLimitErr("rate limit"), ok])
    provider = OpenAIReasoningProvider(
        api_key="sk-test",
        max_retries=2,
        retry_base_delay_seconds=0.001,
        client=client,
    )
    resp = await provider.reason(_req())
    assert resp.retry_count == 1
    assert client.chat.completions.create.await_count == 2


async def test_openai_auth_error_is_never_retried() -> None:
    class AuthErr(Exception):
        status_code = 401

    client = _mock_client(side_effect=AuthErr("invalid_api_key"))
    provider = OpenAIReasoningProvider(
        api_key="sk-bad",
        max_retries=3,
        retry_base_delay_seconds=0.001,
        client=client,
    )
    with pytest.raises(ProviderAuthError):
        await provider.reason(_req())
    assert client.chat.completions.create.await_count == 1


async def test_openai_bad_request_is_never_retried() -> None:
    class BadReq(Exception):
        status_code = 400

    client = _mock_client(side_effect=BadReq("bad schema"))
    provider = OpenAIReasoningProvider(
        api_key="sk-test",
        max_retries=3,
        retry_base_delay_seconds=0.001,
        client=client,
    )
    with pytest.raises(ProviderExecutionError):
        await provider.reason(_req())
    assert client.chat.completions.create.await_count == 1


async def test_openai_timeout_exhausts_retries() -> None:
    async def slow(**kwargs):
        await asyncio.sleep(0.2)

    client = _mock_client(side_effect=slow)
    provider = OpenAIReasoningProvider(
        api_key="sk-test",
        timeout_seconds=0.02,
        max_retries=1,
        retry_base_delay_seconds=0.001,
        client=client,
    )
    with pytest.raises(ProviderTimeoutError):
        await provider.reason(_req())
    assert client.chat.completions.create.await_count == 2


async def test_openai_empty_response_raises_invalid_response() -> None:
    raw = SimpleNamespace(
        model="gpt-4.1",
        choices=[SimpleNamespace(message=SimpleNamespace(content="   "))],
        usage=None,
    )
    provider = OpenAIReasoningProvider(api_key="sk-test", client=_mock_client(return_value=raw))
    with pytest.raises(ProviderResponseError):
        await provider.reason(_req())
