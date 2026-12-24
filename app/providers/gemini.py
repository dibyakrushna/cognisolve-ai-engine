"""Google Gemini multimodal extraction provider using the official google-genai SDK.

All Google Gen AI SDK imports and response objects remain strictly isolated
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
from app.providers.base import ProviderHealth, ProviderResponse, VisionExtractionProvider

logger = get_logger(__name__)

_TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_STATUS_CODES = frozenset({401, 403})
_TRANSIENT_MARKERS = (
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "internal error",
    "internal server error",
    "status: internal",
    "overloaded",
    "rate limit",
    "temporarily unavailable",
)
_AUTH_MARKERS = (
    "unauthenticated",
    "permission_denied",
    "api_key_invalid",
    "api key not valid",
    "unauthorized",
    "forbidden",
)


class GeminiProvider(VisionExtractionProvider, ABC):
    """Abstract base class for Google Gemini extraction adapters."""

    @property
    def provider_name(self) -> str:
        return "gemini"


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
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
    usage = getattr(raw_response, "usage_metadata", None)
    if usage is None:
        return None, None, None

    def _safe_int(value: Any) -> int | None:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, int) and value >= 0:
            return value
        return None

    return (
        _safe_int(getattr(usage, "prompt_token_count", None)),
        _safe_int(getattr(usage, "candidates_token_count", None)),
        _safe_int(getattr(usage, "total_token_count", None)),
    )


def _extract_extra_token_counts(raw_response: Any) -> tuple[int | None, int | None]:
    """Read optional Gemini thought_tokens and cached_tokens without fabricating values."""
    usage = getattr(raw_response, "usage_metadata", None)
    if usage is None:
        return None, None

    def _safe_int(value: Any) -> int | None:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, int) and value >= 0:
            return value
        return None

    return (
        _safe_int(getattr(usage, "thoughts_token_count", None)),
        _safe_int(getattr(usage, "cached_content_token_count", None)),
    )


def _extract_text(raw_response: Any) -> str:
    """Safely extract text content from a Gemini response object."""
    text = getattr(raw_response, "text", None)
    if isinstance(text, str) and text.strip():
        return text

    candidates = getattr(raw_response, "candidates", None)
    if candidates:
        parts_text: list[str] = []
        for candidate in candidates:
            content = getattr(candidate, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str):
                    parts_text.append(part_text)
        joined = "".join(parts_text).strip()
        if joined:
            return joined

    raise ProviderResponseError("gemini", "Gemini returned an empty response payload.")


class GoogleGenAIGeminiProvider(GeminiProvider):
    """Concrete async Gemini provider backed by the official google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "gemini-2.5-pro",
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
        from google import genai

        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _build_request_parts_and_config(
        self,
        *,
        image_bytes: bytes,
        mime_type: str,
        prompt: str | None,
        response_schema: dict[str, Any] | None,
    ) -> tuple[list[Any], Any]:
        from google.genai import types

        parts: list[Any] = [types.Part.from_bytes(data=image_bytes, mime_type=mime_type)]
        if prompt:
            parts.append(prompt)

        config_kwargs: dict[str, Any] = {
            "temperature": self._temperature,
            "response_mime_type": "application/json",
        }
        if response_schema is not None:
            config_kwargs["response_json_schema"] = response_schema

        config = types.GenerateContentConfig(**config_kwargs)
        return parts, config

    async def health_check(self) -> ProviderHealth:
        configured = bool(self._api_key or self._client is not None)
        return ProviderHealth(
            provider_name=self.provider_name,
            configured=configured,
            model=self._model,
            detail="Configured." if configured else "GEMINI_API_KEY is not set.",
        )

    async def extract_question(
        self,
        *,
        image_bytes: bytes,
        mime_type: str,
        prompt: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ProviderResponse:
        client = self._get_client()
        meta = metadata or {}
        response_schema = meta.get("response_schema")
        model_name = meta.get("model") or self._model
        parts, config = self._build_request_parts_and_config(
            image_bytes=image_bytes,
            mime_type=mime_type,
            prompt=prompt,
            response_schema=response_schema,
        )

        last_exc: BaseException | None = None
        started_at = perf_counter()

        for attempt in range(self._max_retries + 1):
            try:
                raw_response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=model_name,
                        contents=parts,
                        config=config,
                    ),
                    timeout=self._timeout_seconds,
                )
                latency_ms = (perf_counter() - started_at) * 1000.0
                content = _extract_text(raw_response)
                input_tokens, output_tokens, total_tokens = _extract_token_counts(raw_response)
                thought_tokens, cached_tokens = _extract_extra_token_counts(raw_response)

                logger.info(
                    "Gemini extraction call completed",
                    extra={
                        "provider": self.provider_name,
                        "model": model_name,
                        "retry_count": attempt,
                        "latency_ms": round(latency_ms, 2),
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "thought_tokens": thought_tokens,
                        "cached_tokens": cached_tokens,
                        "total_tokens": total_tokens,
                    },
                )

                return ProviderResponse(
                    provider_name=self.provider_name,
                    model=model_name,
                    content=content,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                    retry_count=attempt,
                    latency_ms=round(latency_ms, 2),
                    metadata={
                        "prompt_version": meta.get("prompt_version"),
                        "thought_tokens": thought_tokens,
                        "cached_tokens": cached_tokens,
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
                        "Gemini extraction timed out after retries",
                        extra={"model": model_name, "retry_count": attempt},
                    )
                    raise ProviderTimeoutError(self.provider_name, self._timeout_seconds) from exc
            except Exception as exc:
                if _is_auth_error(exc):
                    logger.error(
                        "Gemini authentication error (not retried)",
                        extra={"model": model_name, "status_code": _extract_status_code(exc)},
                    )
                    raise ProviderAuthError(self.provider_name) from exc
                if not _is_transient_error(exc):
                    logger.warning(
                        "Gemini permanent provider error (not retried)",
                        extra={
                            "model": model_name,
                            "status_code": _extract_status_code(exc),
                            "error_type": type(exc).__name__,
                        },
                    )
                    raise ProviderExecutionError(
                        self.provider_name,
                        f"Gemini rejected the extraction request ({type(exc).__name__}).",
                    ) from exc
                last_exc = exc
                if attempt >= self._max_retries:
                    logger.warning(
                        "Gemini transient error exhausted retries",
                        extra={
                            "model": model_name,
                            "retry_count": attempt,
                            "error_type": type(exc).__name__,
                        },
                    )
                    raise ProviderExecutionError(
                        self.provider_name,
                        f"Gemini extraction failed after {attempt + 1} attempts.",
                    ) from exc

            delay = self._retry_base_delay_seconds * (2**attempt)
            logger.info(
                "Retrying transient Gemini extraction failure",
                extra={"model": model_name, "attempt": attempt + 1, "delay_seconds": delay},
            )
            await asyncio.sleep(delay)

        raise ProviderExecutionError(
            self.provider_name,
            f"Gemini extraction failed ({type(last_exc).__name__ if last_exc else 'unknown'}).",
        )

    async def close(self) -> None:
        if self._client is None:
            return
        aio = getattr(self._client, "aio", None)
        aclose = getattr(aio, "aclose", None)
        if callable(aclose):
            await aclose()
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()
        self._client = None
