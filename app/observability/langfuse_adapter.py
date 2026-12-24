"""Optional lazy-imported Langfuse tracing adapter with async-safe lifecycle.

Never required for application startup; degrades safely when disabled,
unconfigured, or when the optional `langfuse` package is not installed.
All synchronous SDK operations execute off the event loop via asyncio.to_thread.
"""

import asyncio
from typing import Any

from app.core.logging import get_logger, sanitize_mapping
from app.observability.context import TraceContext
from app.observability.langfuse_hook import LangfuseTracingHook
from app.observability.metrics import TokenUsage

logger = get_logger(__name__)


class LangfuseAdapter(LangfuseTracingHook):
    """Application-managed, async-safe Langfuse adapter."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._enabled = enabled
        self._public_key = public_key.strip() if public_key else None
        self._secret_key = secret_key.strip() if secret_key else None
        self._host = host
        self._client = client
        self._closed = False
        self._init_failed = False

    def is_enabled(self) -> bool:
        if not self._enabled or self._closed or self._init_failed:
            return False
        if self._client is not None:
            return True
        return bool(self._public_key and self._secret_key)

    def _create_client_sync(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.is_enabled():
            return None
        try:
            from langfuse import Langfuse  # type: ignore[import-not-found]
        except ImportError:
            logger.warning("Langfuse enabled but optional 'langfuse' package is not installed.")
            self._init_failed = True
            return None
        kwargs: dict[str, Any] = {
            "public_key": self._public_key,
            "secret_key": self._secret_key,
        }
        if self._host:
            kwargs["host"] = self._host
        try:
            self._client = Langfuse(**kwargs)
            return self._client
        except Exception as exc:
            logger.warning(
                "Langfuse initialization failed; continuing with tracing disabled",
                extra={"error_type": type(exc).__name__},
            )
            self._init_failed = True
            return None

    async def initialize(self) -> None:
        """Initialize the underlying Langfuse client once off the event loop."""
        if not self.is_enabled() or self._client is not None:
            return
        await asyncio.to_thread(self._create_client_sync)

    def _record_span_sync(
        self,
        *,
        client: Any,
        context: TraceContext,
        name: str,
        usage: TokenUsage | None,
        safe_meta: dict[str, Any],
    ) -> None:
        trace_fn = getattr(client, "trace", None)
        if callable(trace_fn):
            payload_meta = dict(safe_meta)
            if usage is not None:
                payload_meta["usage"] = usage.model_dump()
            trace_fn(
                id=context.trace_id,
                name=name,
                session_id=context.correlation_id,
                metadata=payload_meta,
            )

    async def record_span(
        self,
        *,
        context: TraceContext,
        name: str,
        usage: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not self.is_enabled():
            return
        try:
            client = self._client
            if client is None:
                client = await asyncio.to_thread(self._create_client_sync)
            if client is None:
                return
            safe_meta = sanitize_mapping(metadata or {})
            await asyncio.to_thread(
                self._record_span_sync,
                client=client,
                context=context,
                name=name,
                usage=usage,
                safe_meta=safe_meta,
            )
        except Exception as exc:
            logger.warning(
                "Langfuse span emission failed; continuing request",
                extra={"span_name": name, "error_type": type(exc).__name__},
            )

    def _close_client_sync(self, client: Any) -> None:
        flush_fn = getattr(client, "flush", None)
        if callable(flush_fn):
            flush_fn()
        shutdown_fn = getattr(client, "shutdown", None)
        if callable(shutdown_fn):
            shutdown_fn()

    async def aclose(self) -> None:
        """Idempotently flush pending events and shut down the Langfuse client."""
        if self._closed:
            return
        self._closed = True
        client = self._client
        self._client = None
        if client is None:
            return
        try:
            await asyncio.to_thread(self._close_client_sync, client)
        except Exception as exc:
            logger.warning(
                "Langfuse shutdown/flush failed",
                extra={"error_type": type(exc).__name__},
            )
