# Streaming Protocol (SSE) — Cognisolve AI Engine

> **Status:** Design specification only. SSE streaming endpoints are **not** implemented yet (planned for Phase 4).

## Goals

- Progressive, low-latency delivery using **Server-Sent Events (SSE)**.
- Typed, Pydantic-validated event payloads (never emit malformed partial JSON).
- Deterministic event ordering with correlation IDs on every event.
- Explicit error, cancellation, and terminal events for every stream.
- Non-blocking async generators.

## Planned Event Envelope

Each SSE message will use standard `event:` and `data:` fields where `data:` is a single-line JSON object matching a typed schema:

```json
{
  "event_id": "evt_001",
  "sequence": 1,
  "event_type": "stage_started",
  "correlation_id": "req-corr-12345",
  "trace_id": "trace-abc",
  "timestamp": "2026-12-24T12:00:00Z",
  "payload": {}
}
```

## Planned Event Ordering

1. `request_accepted`
2. `extraction_started` → `extraction_completed` (or uncertainty warning)
3. `reasoning_started` → `reasoning_completed`
4. `verification_started` → `verification_completed`
5. `governance_completed` (`PASS` / `REVIEW` / `BLOCK`)
6. **Terminal event (exactly one):**
   - `completed` — pipeline finished cleanly with final structured result
   - `error` — unrecoverable failure with canonical `ErrorResponse` payload
   - `cancelled` — client disconnect or explicit cancellation

## Guarantees

- `sequence` strictly increases starting at `1`.
- Every completed, failed, or cancelled stream emits a terminal event.
- Secrets, API keys, and raw image payloads are never included in stream events.
