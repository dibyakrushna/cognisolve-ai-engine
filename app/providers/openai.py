"""OpenAI reasoning provider using the official OpenAI Python SDK.

All OpenAI SDK imports and raw response objects remain strictly isolated
within this module so core business logic stays vendor-agnostic.
"""

from abc import ABC
import asyncio
from time import perf_counter
from typing import Any

from app.core.exceptions import (
    ProviderAuthError,
    ProviderExecutionError,
    ProviderNotConfiguredError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from app.core.logging import get_logger
from app.providers.base import (
    ProviderHealth,
    ProviderRequest,
    ProviderResponse,
    ReasoningProvider,
)

logger = get_logger(__name__)

_TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_STATUS_CODES = frozenset({401, 403})
_TRANSIENT_MARKERS = (
    "rate limit",
    "rate_limit",
    "temporarily unavailable",
    "overloaded",
    "server error",
    "connection error",
    "timeout",
)
_AUTH_MARKERS = (
    "invalid_api_key",
    "incorrect api key",
    "authentication",
    "unauthorized",
    "permission",
    "forbidden",
)


class OpenAIProvider(ReasoningProvider, ABC):
    """Abstract base class for OpenAI reasoning adapters."""

    @property
    def provider_name(self) -> str:
        return "openai"


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def _is_auth_error(exc: BaseException) -> bool:
    code = _extract_status_code(exc)
    if code in _AUTH_STATUS_CODES:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _AUTH_MARKERS)


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError)):
        return True
    code = _extract_status_code(exc)
    if code is not None:
        return code in _TRANSIENT_STATUS_CODES
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def _extract_token_counts(raw_response: Any) -> tuple[int | None, int | None, int | None]:
    """Read provider-reported token usage without fabricating missing values."""
    usage = getattr(raw_response, "usage", None)
    if usage is None:
        return None, None, None

    def _safe_int(value: Any) -> int | None:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, int) and value >= 0:
            return value
        return None

    return (
        _safe_int(getattr(usage, "prompt_tokens", None)),
        _safe_int(getattr(usage, "completion_tokens", None)),
        _safe_int(getattr(usage, "total_tokens", None)),
    )


def _extract_text(raw_response: Any) -> str:
    """Safely extract message content text from an OpenAI ChatCompletion response."""
    choices = getattr(raw_response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content
    raise ProviderResponseError("openai", "OpenAI returned an empty response payload.")


class OpenAIReasoningProvider(OpenAIProvider):
    """Concrete async OpenAI provider backed by openai.AsyncOpenAI."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gpt-4.1",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_base_delay_seconds: float = 0.5,
        temperature: float = 0.0,
        client: Any | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay_seconds = retry_base_delay_seconds
        self._temperature = temperature
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise ProviderNotConfiguredError(self.provider_name)
        from openai import AsyncOpenAI

        # Disable SDK-level retries so our bounded retry policy controls attempts/metadata.
        self._client = AsyncOpenAI(
            api_key=self._api_key,
            timeout=self._timeout_seconds,
            max_retries=0,
        )
        return self._client

    async def health_check(self) -> ProviderHealth:
        configured = bool(self._api_key or self._client is not None)
        return ProviderHealth(
            provider_name=self.provider_name,
            configured=configured,
            model=self._model,
            detail="Configured." if configured else "OPENAI_API_KEY is not set.",
        )

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        client = self._get_client()
        meta = request.metadata or {}
        model_name = request.model or self._model
        system_prompt = meta.get("system_prompt")
        response_schema = meta.get("response_schema")
        schema_name = meta.get("schema_name", "reasoning_result")

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": str(system_prompt)})
        messages.append({"role": "user", "content": request.prompt})

        create_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": self._temperature,
        }
        if isinstance(response_schema, dict):
            create_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": response_schema,
                },
            }
        else:
            create_kwargs["response_format"] = {"type": "json_object"}

        last_exc: BaseException | None = None
        started_at = perf_counter()

        for attempt in range(self._max_retries + 1):
            try:
                raw_response = await asyncio.wait_for(
                    client.chat.completions.create(**create_kwargs),
                    timeout=self._timeout_seconds,
                )
                latency_ms = (perf_counter() - started_at) * 1000.0
                content = _extract_text(raw_response)
                input_tokens, output_tokens, total_tokens = _extract_token_counts(raw_response)
                resolved_model = getattr(raw_response, "model", None) or model_name

                logger.info(
                    "OpenAI reasoning call completed",
                    extra={
                        "provider": self.provider_name,
                        "model": resolved_model,
                        "retry_count": attempt,
                        "latency_ms": round(latency_ms, 2),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": total_tokens,
                    },
                )

                return ProviderResponse(
                    provider_name=self.provider_name,
                    model=resolved_model,
                    content=content,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    retry_count=attempt,
                    latency_ms=round(latency_ms, 2),
                    metadata={
                        "prompt_version": meta.get("prompt_version"),
                        "usage_available": any(
                            v is not None for v in (input_tokens, output_tokens, total_tokens)
                        ),
                    },
                )
            except ProviderResponseError:
                raise
            except (TimeoutError, asyncio.TimeoutError) as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    logger.warning(
                        "OpenAI reasoning timed out after retries",
                        extra={"model": model_name, "retry_count": attempt},
                    )
                    raise ProviderTimeoutError(self.provider_name, self._timeout_seconds) from exc
            except Exception as exc:
                if _is_auth_error(exc):
                    logger.error(
                        "OpenAI authentication error (not retried)",
                        extra={"model": model_name, "status_code": _extract_status_code(exc)},
                    )
                    raise ProviderAuthError(self.provider_name) from exc
                if not _is_transient_error(exc):
                    logger.warning(
                        "OpenAI permanent provider error (not retried)",
                        extra={
                            "model": model_name,
                            "status_code": _extract_status_code(exc),
                            "error_type": type(exc).__name__,
                        },
                    )
                    raise ProviderExecutionError(
                        self.provider_name,
                        f"OpenAI rejected the reasoning request ({type(exc).__name__}).",
                    ) from exc
                last_exc = exc
                if attempt >= self._max_retries:
                    logger.warning(
                        "OpenAI transient error exhausted retries",
                        extra={
                            "model": model_name,
                            "retry_count": attempt,
                            "error_type": type(exc).__name__,
                        },
                    )
                    raise ProviderExecutionError(
                        self.provider_name,
                        f"OpenAI reasoning failed after {attempt + 1} attempts.",
                    ) from exc

            delay = self._retry_base_delay_seconds * (2**attempt)
            logger.info(
                "Retrying transient OpenAI reasoning failure",
                extra={"model": model_name, "attempt": attempt + 1, "delay_seconds": delay},
            )
            await asyncio.sleep(delay)

        raise ProviderExecutionError(
            self.provider_name,
            f"OpenAI reasoning failed ({type(last_exc).__name__ if last_exc else 'unknown'}).",
        )

    async def close(self) -> None:
        if self._client is None:
            return
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            result = close_fn()
            if asyncio.iscoroutine(result):
                await result
        self._client = None
