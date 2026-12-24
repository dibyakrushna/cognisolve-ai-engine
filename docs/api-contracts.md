# API Contracts — Cognisolve AI Engine

All HTTP contracts use Pydantic v2 schemas and propagate the `X-Correlation-ID` header (configurable via `CORRELATION_ID_HEADER`).

## Implemented Endpoints

### `GET /health`
Liveness probe. Does not contact external providers.

### `GET /ready`
Readiness probe reporting configuration and optional provider/Langfuse status.

### `POST /api/v1/extraction` (Phase 2)
Multipart image upload (`file`: PNG, JPEG, or WebP).

- **Response `200 OK`:** `ExtractionResponse`:
  - `request_id`
  - `status`: `"completed"` | `"needs_review"`
  - `extraction`: `ExtractedQuestion` (verbatim text, type, subject, MCQ options, math expressions, tables, diagram descriptions, missing/unreadable regions, uncertainty)
  - `validation`: `ExtractionValidationResult` (`is_valid`, `needs_review`, `status`, `issues`)
  - `uncertainty`: `ExtractionUncertaintyInfo`
  - `usage`: `ExtractionUsageMetadata` (`provider`, `model`, `prompt_version`, `input_tokens`, `output_tokens`, `total_tokens`, `latency_ms`, `retry_count` — tokens are `null` when unavailable)
  - `image`: `ImageMetadata` (format, mime type, original/processed dimensions & byte sizes, `was_resized`)
  - `reextraction_attempted`: `bool`
- **Errors (`ErrorResponse`):** `400` (empty/corrupt/bad dims), `413` (oversized), `415` (unsupported format), `502` (provider/auth/invalid response), `503` (missing Gemini key), `504` (timeout).

### `POST /api/v1/extraction/stream` (Phase 2)
Same multipart upload contract returning `text/event-stream`. Emits `ExtractionStreamEvent` frames per [streaming-protocol.md](streaming-protocol.md).

### Canonical Error Response (`ErrorResponse`)

```json
{
  "error_code": "PROVIDER_TIMEOUT",
  "message": "Provider 'gemini' timed out after 30.0s.",
  "correlation_id": "req-corr-12345",
  "details": [],
  "metadata": {}
}
```

## Planned Endpoints (Phase 3+ — Not Yet Implemented)

- `POST /v1/solve` and `POST /v1/solve/stream` — Full extraction → reasoning → verification → governance pipeline.
