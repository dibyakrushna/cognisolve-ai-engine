# ADR 0003: Use Typed Server-Sent Events (SSE) for Progressive Streaming

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

Solving multimodal questions spans multiple async stages. Clients need progressive status updates without WebSocket complexity or malformed partial JSON chunks.

## Decision

Use **Server-Sent Events (SSE)** for future progressive streaming endpoints (`POST /v1/solve/stream`) with:
- Pydantic-validated event envelopes and payloads.
- Strictly increasing sequence numbers and correlation IDs.
- Exactly one terminal event (`completed`, `error`, or `cancelled`).

## Consequences

- Works cleanly over standard HTTP/1.1+ and proxies, including the future Spring Boot service.
- Guarantees structured, parseable JSON on every event.
- Implementation is deferred to Phase 4.
