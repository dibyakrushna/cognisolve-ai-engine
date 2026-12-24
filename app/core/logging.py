"""Structured application logging with sensitive data redaction."""

from contextvars import ContextVar
from datetime import UTC, datetime
import json
import logging
import re
import sys
from typing import Any

REDACTED = "[REDACTED]"

# ContextVar populated by request middleware / observability TraceContext.
correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)

SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "authorization",
    "auth_token",
    "access_token",
    "refresh_token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "set-cookie",
    "image",
    "image_bytes",
    "image_base64",
    "screenshot",
    "data_url",
    "base64",
)

# Conservative secret patterns matched in free-form log messages.
_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-\._~\+/]+=*"),
    re.compile(r"data:image/[a-zA-Z0-9\+\-\.]+;base64,[A-Za-z0-9\+/=]+"),
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


def is_sensitive_key(key: str) -> bool:
    """Return True if a dictionary or attribute key indicates sensitive data."""
    lowered = key.lower()
    return any(token in lowered for token in SENSITIVE_KEY_TOKENS)


def redact_text(value: str) -> str:
    """Redact known secret or inline base64 image patterns from a string."""
    redacted = value
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub(REDACTED, redacted)
    return redacted


def sanitize_mapping(data: Any) -> Any:
    """Recursively redact sensitive keys and secret-like string values."""
    if isinstance(data, dict):
        return {
            key: REDACTED if isinstance(key, str) and is_sensitive_key(key) else sanitize_mapping(val)
            for key, val in data.items()
        }
    if isinstance(data, list):
        return [sanitize_mapping(item) for item in data]
    if isinstance(data, tuple):
        return tuple(sanitize_mapping(item) for item in data)
    if isinstance(data, (bytes, bytearray, memoryview)):
        return REDACTED
    if isinstance(data, str):
        return redact_text(data)
    return data


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with redaction and correlation ID."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }

        corr_id = getattr(record, "correlation_id", None) or correlation_id_var.get()
        if corr_id:
            payload["correlation_id"] = corr_id

        trace_id = getattr(record, "trace_id", None)
        if trace_id:
            payload["trace_id"] = trace_id

        extra_fields: dict[str, Any] = {}
        for key, value in record.__dict__.items():
            if key in _STANDARD_RECORD_ATTRS or key in {"correlation_id", "trace_id"}:
                continue
            extra_fields[key] = REDACTED if is_sensitive_key(key) else sanitize_mapping(value)

        if extra_fields:
            payload["context"] = extra_fields

        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


class SafeTextFormatter(logging.Formatter):
    """Human-readable text formatter that applies redaction and correlation ID."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).isoformat()
        corr_id = getattr(record, "correlation_id", None) or correlation_id_var.get() or "-"
        message = redact_text(record.getMessage())
        base = f"{timestamp} | {record.levelname:<8} | {corr_id} | {record.name} | {message}"
        if record.exc_info:
            base = f"{base}\n{redact_text(self.formatException(record.exc_info))}"
        return base


def configure_logging(log_level: str = "INFO", log_format: str = "json") -> None:
    """Configure root logger for structured JSON or redacted text output."""
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level.upper())

    handler = logging.StreamHandler(sys.stdout)
    if log_format.lower() == "text":
        handler.setFormatter(SafeTextFormatter())
    else:
        handler.setFormatter(StructuredJsonFormatter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
