# API Contracts — Cognisolve AI Engine

All HTTP contracts use Pydantic v2 schemas and propagate the `X-Correlation-ID` header (configurable via `CORRELATION_ID_HEADER`).

## Implemented Endpoints (Phase 1)

### `GET /health`

Liveness probe. Does not contact external providers.

**Response `200 OK`:**
```json
{
  "status": "ok",
  "service": "cognisolve-ai-engine",
  "version": "0.1.0",
  "environment": "development"
}
```

### `GET /ready`

Readiness probe reporting configuration and optional integration statuses. Provider and Langfuse credentials are optional in Phase 1.

**Response `200 OK`:**
```json
{
  "status": "ready",
  "service": "cognisolve-ai-engine",
  "version": "0.1.0",
  "checks": [
    {"name": "configuration", "status": "ready", "detail": "Settings loaded and validated."},
    {"name": "gemini_provider", "status": "not_configured", "detail": "Optional in Phase 1; GEMINI_API_KEY not set."},
    {"name": "openai_provider", "status": "not_configured", "detail": "Optional in Phase 1; OPENAI_API_KEY not set."},
    {"name": "langfuse", "status": "disabled", "detail": "Optional in Phase 1; not required for startup."}
  ]
}
```

### Canonical Error Response (`ErrorResponse`)

Returned by all exception handlers (`AppError`, `RequestValidationError`, `HTTPException`, unhandled exceptions):

```json
{
  "error_code": "PROVIDER_NOT_CONFIGURED",
  "message": "Provider 'gemini' is not configured.",
  "correlation_id": "req-corr-12345",
  "details": [],
  "metadata": {}
}
```

## Planned Endpoints (Phase 2+ — Not Yet Implemented)

- `POST /v1/solve` — Multipart/image request returning structured extraction, reasoning, verification, and governance decision (exact contract to be finalized in Phase 2/3).
- `POST /v1/solve/stream` — Same input contract returning `text/event-stream` conforming to [streaming-protocol.md](streaming-protocol.md).
- Request/response schemas will keep `extraction`, `reasoning`, `verification`, and `governance` fields clearly separated.
