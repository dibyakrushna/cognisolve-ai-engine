# Streaming Protocol (SSE) — Cognisolve AI Engine

## Status

- **Implemented (Phase 2 — Extraction Only):** `POST /api/v1/extraction/stream` (`ExtractionStreamEvent`, preserved unchanged)
- **Implemented (Phase 4 — Orchestrated Solve):** `POST /api/v1/solve/stream` (`SolveStreamEvent`, with monotonically increasing `sequence` numbering)

## Phase 4 Solve Stream Envelope (`SolveStreamEvent`)

Every frame uses `event: <event_name>` and `data: <single-line JSON>`:

```json
{
  "event": "extraction_completed",
  "sequence": 3,
  "request_id": "req-solve-123",
  "timestamp": "2026-12-24T13:55:00Z",
  "data": {}
}
```

### Deterministic Solve Lifecycle

1. `started` (`sequence=1`)
2. `extraction_started` → `extraction_completed` (full `ExtractionResponse`)
   - *Early stop:* If invalid or `needs_review`, stops before OpenAI and emits terminal `needs_review` with `stopped_early: true`, `reasoning: null`, `verification: null`.
3. `reasoning_started` → `reasoning_completed` (full `ReasoningResponse`)
4. `verification_started` → `verification_completed` (full `VerificationResult`)
5. **Terminal event (exactly one while connected):**
   - `completed` — full `SolveResponse`
   - `needs_review` — full `SolveResponse` (uncertain extraction, non-`solved` reasoning, or SymPy `INCORRECT`)
   - `error` — `stage`, `error_code`, `message`, `status_code`
   - `cancelled` — emitted on `asyncio.CancelledError` while connected

On client disconnect, work stops immediately without starting the next stage and no post-disconnect delivery is claimed.

## Phase 2 Extraction Stream Envelope (`ExtractionStreamEvent`)

Unchanged from Phase 2 (`event`, `request_id`, `timestamp`, `data`; no `sequence` field):
`started` → `processing` → `extraction_started` → `extraction_completed` → `validation_completed` → terminal `completed` | `needs_review` | `error` | `cancelled`.

## Guarantees

- Single-line valid JSON on every event.
- No fabricated progress percentages or fake token-by-token streaming.
- No API keys, credentials, or raw image bytes emitted.
- REST endpoints (`POST /api/v1/extraction`, `POST /api/v1/solve`) reuse the exact same services and return identical final payloads.
