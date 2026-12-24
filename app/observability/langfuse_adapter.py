"""Optional lazy-imported Langfuse tracing adapter.

Never required for application startup; degrades safely when disabled,
unconfigured, or when the optional `langfuse` package is not installed.
"""

from typing import Any

from app.core.logging import get_logger, sanitize_mapping
from app.observability.context import TraceContext
from app.observability.langfuse_hook import LangfuseTracingHook
from app.observability.metrics import TokenUsage

logger = get_logger(__name__)


class LangfuseAdapter(LangfuseTracingHook):
    """Lazy Langfuse adapter that only activates when enabled with credentials."""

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

    def is_enabled(self) -> bool:
        if not self._enabled:
            return False
        if self._client is not None:
            return True
        return bool(self._public_key and self._secret_key)

    def _get_client(self) -> Any | None:
        if not self.is_enabled():
            return None
        if self._client is not None:
            return self._client
        try:
            from langfuse import Langfuse  # type: ignore[import-not-found]
        except ImportError:
            logger.warning("Langfuse enabled but optional 'langfuse' package is not installed.")
            return None
        kwargs: dict[str, Any] = {
            "public_key": self._public_key,
            "secret_key": self._secret_key,
        }
        if self._host:
            kwargs["host"] = self._host
        self._client = Langfuse(**kwargs)
        return self._client

    async def record_span(
        self,
        *,
        context: TraceContext,
        name: str,
        usage: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        client = self._get_client()
        if client is None:
            return
        safe_meta = sanitize_mapping(metadata or {})
        trace_fn = getattr(client, "trace", None)
        if callable(trace_fn):
            trace_fn(
                id=context.trace_id,
                name=name,
                session_id=context.correlation_id,
                metadata={
                    **safe_meta,
                    "usage": usage.model_dump() if usage is not None else None,
                },
            )
