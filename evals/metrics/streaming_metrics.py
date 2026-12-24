"""Deterministic SSE streaming reliability and parity evaluation metrics."""

from pydantic import BaseModel, Field, ValidationError

from app.schemas.streaming import (
    TERMINAL_STREAM_EVENTS,
    ExtractionStreamEvent,
    StreamEventName,
)

EXPECTED_SUCCESS_SEQUENCE: tuple[StreamEventName, ...] = (
    StreamEventName.STARTED,
    StreamEventName.PROCESSING,
    StreamEventName.EXTRACTION_STARTED,
    StreamEventName.EXTRACTION_COMPLETED,
    StreamEventName.VALIDATION_COMPLETED,
)


class StreamingEvaluationResult(BaseModel):
    """Validation result for a captured SSE extraction stream."""

    schema_valid: bool
    sequence_valid: bool
    duplicate_events: list[str] = Field(default_factory=list)
    missing_events: list[str] = Field(default_factory=list)
    terminal_event_count: int = Field(default=0, ge=0)
    terminal_event: str | None = None
    time_to_first_event_ms: float | None = Field(default=None, ge=0.0)
    total_duration_ms: float | None = Field(default=None, ge=0.0)
    rest_stream_consistent: bool | None = None
    issues: list[str] = Field(default_factory=list)


def evaluate_sse_stream(
    raw_events: list[dict],
    *,
    rest_response: dict | None = None,
    time_to_first_event_ms: float | None = None,
    total_duration_ms: float | None = None,
) -> StreamingEvaluationResult:
    """Validate SSE event sequence, schema validity, duplicates, terminal event, and parity."""
    parsed: list[ExtractionStreamEvent] = []
    issues: list[str] = []
    schema_valid = True

    for idx, raw in enumerate(raw_events):
        try:
            parsed.append(ExtractionStreamEvent.model_validate(raw))
        except ValidationError:
            schema_valid = False
            issues.append(f"Event at index {idx} failed ExtractionStreamEvent validation.")

    names = [evt.event for evt in parsed]
    seen: set[StreamEventName] = set()
    duplicates: list[str] = []
    for name in names:
        if name in seen:
            duplicates.append(name.value)
        seen.add(name)

    terminals = [n for n in names if n in TERMINAL_STREAM_EVENTS]
    terminal_event = terminals[-1].value if terminals else None
    if len(terminals) != 1:
        issues.append(f"Expected exactly 1 terminal event, observed {len(terminals)}.")

    is_success_path = terminal_event in (
        StreamEventName.COMPLETED.value,
        StreamEventName.NEEDS_REVIEW.value,
    )
    missing: list[str] = []
    sequence_valid = True
    if is_success_path:
        for req in EXPECTED_SUCCESS_SEQUENCE:
            if req not in seen:
                missing.append(req.value)
        if missing:
            sequence_valid = False
        else:
            observed_prefix = [n for n in names if n in EXPECTED_SUCCESS_SEQUENCE]
            if tuple(observed_prefix) != EXPECTED_SUCCESS_SEQUENCE:
                sequence_valid = False
                issues.append("Lifecycle events appeared out of deterministic order.")
        if names and names[-1] not in TERMINAL_STREAM_EVENTS:
            sequence_valid = False
            issues.append("Terminal event was not the final emitted event.")
    elif not terminals:
        sequence_valid = False

    if duplicates:
        issues.append(f"Duplicate events detected: {duplicates}.")

    rest_consistent: bool | None = None
    if rest_response is not None and terminals and is_success_path:
        terminal_payload = parsed[-1].data
        rest_consistent = terminal_payload == rest_response
        if not rest_consistent:
            issues.append("SSE terminal event payload differs from REST response.")

    return StreamingEvaluationResult(
        schema_valid=schema_valid,
        sequence_valid=sequence_valid,
        duplicate_events=duplicates,
        missing_events=missing,
        terminal_event_count=len(terminals),
        terminal_event=terminal_event,
        time_to_first_event_ms=time_to_first_event_ms,
        total_duration_ms=total_duration_ms,
        rest_stream_consistent=rest_consistent,
        issues=issues,
    )
