"""Tests for deterministic SSE streaming evaluation metrics."""

from evals.metrics import evaluate_sse_stream


def _evt(name: str, req_id: str = "r1", data: dict | None = None) -> dict:
    return {
        "event": name,
        "request_id": req_id,
        "timestamp": "2026-12-24T13:00:00Z",
        "data": data or {},
    }


def test_valid_sse_stream_with_rest_parity() -> None:
    final_payload = {"request_id": "r1", "status": "completed"}
    events = [
        _evt("started"),
        _evt("processing"),
        _evt("extraction_started"),
        _evt("extraction_completed"),
        _evt("validation_completed"),
        _evt("completed", data=final_payload),
    ]
    res = evaluate_sse_stream(
        events,
        rest_response=final_payload,
        time_to_first_event_ms=12.5,
        total_duration_ms=420.0,
    )
    assert res.schema_valid is True
    assert res.sequence_valid is True
    assert res.duplicate_events == []
    assert res.missing_events == []
    assert res.terminal_event_count == 1
    assert res.terminal_event == "completed"
    assert res.rest_stream_consistent is True


def test_sse_stream_detects_duplicates_missing_and_parity_mismatch() -> None:
    events = [
        _evt("started"),
        _evt("started"),
        _evt("extraction_started"),
        _evt("completed", data={"status": "completed", "request_id": "r1"}),
    ]
    res = evaluate_sse_stream(events, rest_response={"status": "needs_review"})
    assert res.sequence_valid is False
    assert "started" in res.duplicate_events
    assert "processing" in res.missing_events
    assert res.rest_stream_consistent is False


def test_sse_stream_detects_missing_terminal_event() -> None:
    events = [_evt("started"), _evt("processing")]
    res = evaluate_sse_stream(events)
    assert res.sequence_valid is False
    assert res.terminal_event_count == 0
    assert res.terminal_event is None
