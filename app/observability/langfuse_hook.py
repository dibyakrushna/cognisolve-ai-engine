"""Integration boundary for Langfuse (not implemented in Phase 1).

Application startup never requires Langfuse credentials or SDK installation.
"""

from abc import ABC, abstractmethod
from typing import Any

from app.observability.context import TraceContext
from app.observability.metrics import TokenUsage


class LangfuseTracingHook(ABC):
    """Abstract hook for future Langfuse trace/span emission."""

    @abstractmethod
    def is_enabled(self) -> bool:
        """Return True only when Langfuse is explicitly enabled and configured."""

    @abstractmethod
    async def record_span(
        self,
        *,
        context: TraceContext,
        name: str,
        usage: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Forward a sanitized trace span to Langfuse."""

    async def aclose(self) -> None:
        """Flush and release any underlying resources (no-op by default)."""
        return None


class NoOpLangfuseHook(LangfuseTracingHook):
    """Default no-op hook used when Langfuse credentials are absent or disabled."""

    def is_enabled(self) -> bool:
        return False

    async def record_span(
        self,
        *,
        context: TraceContext,
        name: str,
        usage: TokenUsage | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        return None
