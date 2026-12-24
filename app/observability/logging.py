"""Trace-aware structured logging helpers with redaction."""

import logging
from typing import Any

from app.core.logging import get_logger, redact_text, sanitize_mapping
from app.observability.context import get_correlation_id, get_trace_context


def get_observed_logger(name: str) -> logging.Logger:
    """Return a module logger compatible with structured JSON formatting."""
    return get_logger(name)


def log_structured_event(
    logger: logging.Logger,
    level: int,
    message: str,
    *,
    fields: dict[str, Any] | None = None,
) -> None:
    """Emit a redacted structured log record enriched with active trace context."""
    extra: dict[str, Any] = {}
    corr_id = get_correlation_id()
    if corr_id:
        extra["correlation_id"] = corr_id

    trace_ctx = get_trace_context()
    if trace_ctx:
        extra["trace_id"] = trace_ctx.trace_id
        extra["span_id"] = trace_ctx.span_id

    if fields:
        extra.update(sanitize_mapping(fields))

    logger.log(level, redact_text(message), extra=extra)
