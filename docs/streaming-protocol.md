# Streaming Protocol (SSE) — Cognisolve AI Engine

## Status

- **Implemented (Phase 2):** `POST /api/v1/extraction/stream`
- **Planned (Phase 4+):** Full end-to-end solving/verification/governance SSE stream.

## Extraction Stream Event Envelope

Every Server-Sent Event frame emitted by `POST /api/v1/extraction/stream` uses:
- `event: <event_name>`
- `data: <single-line JSON>` matching `ExtractionStreamEvent` (`app/schemas/streaming.py`):

```json
{
  "event": "extraction_completed",
  "request_id": "req-ext-123",
  "timestamp": "2026-12-24T13:00:00Z",
  "data": {}
}
```

## Deterministic Lifecycle Ordering

1. `started` — Request accepted; includes `prompt_version`.
2. `processing` — Image signature, bounds, decoding, and optional resizing.
3. `extraction_started` — Gemini extraction call starting; includes safe `image` metadata.
4. `extraction_completed` — Complete structured extraction payload and `usage` metadata (never partial JSON fragments).
5. `validation_completed` — Deterministic validation result and issues.
6. **Terminal Event (exactly one):**
   - `completed` — Payload is the full `ExtractionResponse`.
   - `needs_review` — Payload is the full `ExtractionResponse` with `status: "needs_review"`.
   - `error` — Structured `error_code`, `message`, and `status_code`.
   - `cancelled` — Client disconnected or async task cancelled.

## Provider Streaming Note

Google Gemini returns a complete structured JSON object for extraction. The engine does **not** fabricate token-by-token extraction chunks or synthetic progress percentages; it streams deterministic pipeline lifecycle events progressively while Gemini processes the image.

## Guarantees

- Single-line valid JSON on every event.
- Request correlation ID propagated on every event (`request_id`).
- No API keys, credentials, or raw image bytes emitted.
- REST endpoint `POST /api/v1/extraction` reuses the exact same `ExtractionService` and returns the identical final `ExtractionResponse`.
