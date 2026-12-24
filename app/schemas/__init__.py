"""Shared Pydantic request/response schemas."""

from app.schemas.common import DependencyStatus, HealthResponse, ReadinessResponse
from app.schemas.errors import ErrorDetail, ErrorResponse
from app.schemas.streaming import (
    TERMINAL_SOLVE_EVENTS,
    TERMINAL_STREAM_EVENTS,
    ExtractionStreamEvent,
    SolveEventName,
    SolveStreamEvent,
    StreamEventName,
)

__all__ = [
    "DependencyStatus",
    "ErrorDetail",
    "ErrorResponse",
    "ExtractionStreamEvent",
    "HealthResponse",
    "ReadinessResponse",
    "SolveEventName",
    "SolveStreamEvent",
    "StreamEventName",
    "TERMINAL_SOLVE_EVENTS",
    "TERMINAL_STREAM_EVENTS",
]
