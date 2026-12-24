"""Trace context and correlation ID propagation utilities."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Iterator
from uuid import uuid4

from pydantic import BaseModel, Field

from app.core.logging import correlation_id_var


class TraceContext(BaseModel):
    """Per-request tracing context shared across pipeline stages."""

    trace_id: str = Field(default_factory=lambda: uuid4().hex)
    span_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    correlation_id: str = Field(default_factory=lambda: uuid4().hex)
    parent_span_id: str | None = None
    operation_name: str | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    attributes: dict[str, Any] = Field(default_factory=dict)

    def child_span(self, operation_name: str) -> "TraceContext":
        """Create a child span inheriting trace_id and correlation_id."""
        return TraceContext(
            trace_id=self.trace_id,
            parent_span_id=self.span_id,
            correlation_id=self.correlation_id,
            operation_name=operation_name,
        )


trace_context_var: ContextVar[TraceContext | None] = ContextVar("trace_context", default=None)


def get_correlation_id() -> str | None:
    """Return the active request correlation ID if set."""
    return correlation_id_var.get()


def get_trace_context() -> TraceContext | None:
    """Return the active TraceContext if set."""
    return trace_context_var.get()


@contextmanager
def trace_scope(context: TraceContext) -> Iterator[TraceContext]:
    """Bind TraceContext and correlation ID for the duration of a block."""
    corr_token = correlation_id_var.set(context.correlation_id)
    trace_token = trace_context_var.set(context)
    try:
        yield context
    finally:
        trace_context_var.reset(trace_token)
        correlation_id_var.reset(corr_token)
