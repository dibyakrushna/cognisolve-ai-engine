"""Typed SSE event schemas shared by streaming endpoints and services."""

from datetime import UTC, datetime
from enum import Enum
import json
from typing import Any

from pydantic import BaseModel, Field


class StreamEventName(str, Enum):
    """Deterministic lifecycle and terminal SSE event names for extraction."""

    STARTED = "started"
    PROCESSING = "processing"
    EXTRACTION_STARTED = "extraction_started"
    EXTRACTION_COMPLETED = "extraction_completed"
    VALIDATION_COMPLETED = "validation_completed"
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    ERROR = "error"
    CANCELLED = "cancelled"


TERMINAL_STREAM_EVENTS: frozenset[StreamEventName] = frozenset(
    {
        StreamEventName.COMPLETED,
        StreamEventName.NEEDS_REVIEW,
        StreamEventName.ERROR,
        StreamEventName.CANCELLED,
    }
)


class ExtractionStreamEvent(BaseModel):
    """Common Pydantic envelope emitted for every SSE event."""

    event: StreamEventName
    request_id: str = Field(..., min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Serialize as a valid single-line JSON Server-Sent Event frame."""
        payload = self.model_dump(mode="json")
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return f"event: {self.event.value}\ndata: {serialized}\n\n"


class SolveEventName(str, Enum):
    """Deterministic lifecycle and terminal SSE event names for orchestrated solve."""

    STARTED = "started"
    EXTRACTION_STARTED = "extraction_started"
    EXTRACTION_COMPLETED = "extraction_completed"
    REASONING_STARTED = "reasoning_started"
    REASONING_COMPLETED = "reasoning_completed"
    VERIFICATION_STARTED = "verification_started"
    VERIFICATION_COMPLETED = "verification_completed"
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    ERROR = "error"
    CANCELLED = "cancelled"


TERMINAL_SOLVE_EVENTS: frozenset[SolveEventName] = frozenset(
    {
        SolveEventName.COMPLETED,
        SolveEventName.NEEDS_REVIEW,
        SolveEventName.ERROR,
        SolveEventName.CANCELLED,
    }
)


class SolveStreamEvent(BaseModel):
    """Typed SSE envelope for Phase 4 end-to-end orchestration streaming."""

    event: SolveEventName
    sequence: int = Field(..., ge=1)
    request_id: str = Field(..., min_length=1)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data: dict[str, Any] = Field(default_factory=dict)

    def to_sse(self) -> str:
        """Serialize as a valid single-line JSON Server-Sent Event frame."""
        payload = self.model_dump(mode="json")
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return f"event: {self.event.value}\ndata: {serialized}\n\n"
