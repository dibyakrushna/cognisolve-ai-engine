# ADR 0003: Use Typed Server-Sent Events (SSE) for Progressive Streaming

- **Status:** Accepted
- **Date:** 2026-12-24
- **Updated:** 2026-12-24 (Reconciled with Phase 2 extraction-only SSE implementation)

## Context

Solving multimodal questions spans multiple async stages. Clients need progressive status updates without WebSocket complexity or malformed partial JSON chunks.

## Decision

Use **Server-Sent Events (SSE)** for progressive streaming endpoints with:
- Pydantic-validated event envelopes and payloads (single-line valid JSON).
- Request correlation IDs on every event (`request_id`).
- Exactly one terminal event per stream.

### Current vs Planned Envelopes

- **Implemented (Phase 2 — extraction-only SSE `POST /api/v1/extraction/stream`):**
  `ExtractionStreamEvent` (`app/schemas/streaming.py`) contains `event`, `request_id`, `timestamp`, and `data`. It emits deterministic lifecycle ordering (`started` → `processing` → `extraction_started` → `extraction_completed` → `validation_completed` → terminal `completed` | `needs_review` | `error` | `cancelled`). It does **not** currently emit a `sequence` field.
- **Planned (Phase 4 — end-to-end orchestration SSE `POST /v1/solve/stream`):**
  Will extend the streaming protocol across extraction, reasoning, verification, and governance, including strictly increasing `sequence` numbering.

## Consequences

- Works cleanly over standard HTTP/1.1+ and proxies, including the future Spring Boot service.
- Guarantees structured, parseable JSON on every event.
- Keeps the Phase 2 extraction stream simple while explicitly scoping full-pipeline orchestration and `sequence` numbering to Phase 4.
