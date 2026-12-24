"""Tests for trace context, correlation ID propagation, metrics, and log redaction."""

import json
import logging

from app.core.logging import REDACTED, StructuredJsonFormatter
from app.observability import (
    TokenUsage,
    TraceContext,
    get_correlation_id,
    get_trace_context,
    measure_latency,
    trace_scope,
)


def test_trace_context_and_child_span_inheritance() -> None:
    parent = TraceContext(correlation_id="corr-parent", operation_name="solve")
    child = parent.child_span("extraction")
    assert child.trace_id == parent.trace_id
    assert child.correlation_id == parent.correlation_id
    assert child.parent_span_id == parent.span_id
    assert child.span_id != parent.span_id


def test_trace_scope_propagates_and_resets_correlation_id() -> None:
    assert get_correlation_id() is None
    assert get_trace_context() is None

    ctx = TraceContext(correlation_id="corr-scoped-1", operation_name="verify")
    with trace_scope(ctx):
        assert get_correlation_id() == "corr-scoped-1"
        assert get_trace_context() is ctx

    assert get_correlation_id() is None
    assert get_trace_context() is None


def test_structured_logging_excludes_sensitive_information() -> None:
    formatter = StructuredJsonFormatter()
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Calling provider with key sk-abc123456789012345 and AIzaSyDummyKeyValue1234567890",
        args=(),
        exc_info=None,
    )
    record.api_key = "super-secret-value"
    record.image_base64 = "iVBORw0KGgoAAAANSUhEUg=="
    record.payload = {
        "authorization": "Bearer secret-token",
        "screenshot": b"\x89PNG\r\n",
        "model": "gemini-2.5-pro",
    }

    ctx = TraceContext(correlation_id="corr-redact-1")
    with trace_scope(ctx):
        formatted = formatter.format(record)

    data = json.loads(formatted)
    assert data["correlation_id"] == "corr-redact-1"
    assert "sk-abc123456789012345" not in data["message"]
    assert "AIzaSyDummyKeyValue1234567890" not in data["message"]
    assert data["context"]["api_key"] == REDACTED
    assert data["context"]["image_base64"] == REDACTED
    assert data["context"]["payload"]["authorization"] == REDACTED
    assert data["context"]["payload"]["screenshot"] == REDACTED
    assert data["context"]["payload"]["model"] == "gemini-2.5-pro"


async def test_measure_latency_and_token_usage_schema() -> None:
    async with measure_latency("unit_op", correlation_id="corr-lat-1") as bucket:
        usage = TokenUsage(provider="openai", model="gpt-4.1", input_tokens=120, output_tokens=80)

    assert len(bucket) == 1
    assert bucket[0].operation == "unit_op"
    assert bucket[0].duration_ms >= 0.0
    assert usage.total_tokens == 200
