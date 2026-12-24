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

### `POST /api/v1/reasoning` (Phase 3)
Independent single-call structured OpenAI reasoning endpoint.

- **Request:** `ReasoningRequest` (`extraction: ExtractedQuestion`, optional `request_id`).
- **Response `200 OK`:** `ReasoningResponse` (`request_id`, `solution_status`, `deterministic_verified: false`, `verification_status: "not_verified"`, `reasoning: ReasoningResult`, `uncertainty_inherited`, `usage: ReasoningUsageMetadata`).
- **Errors (`ErrorResponse`):** `502` (provider/auth/malformed JSON), `503` (missing `OPENAI_API_KEY`), `504` (timeout).

### `POST /api/v1/verify` (Phase 3)
Independent deterministic SymPy mathematical verification endpoint (no OpenAI or Gemini credentials required).

- **Request:** `VerificationRequest` (`check_type`: `"equivalence"` | `"substitution"` | `"numeric"`, `expression` or `equation` + `variable`, `proposed_answer`, `tolerance`).
- **Response `200 OK`:** `VerificationResult` (`status`: `"VERIFIED"` | `"INCORRECT"` | `"UNVERIFIABLE"`, `method`, `reason`, `expression`, `proposed_answer`, `details`).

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

## Planned Endpoints (Phase 4+ — Not Yet Implemented)

- `POST /v1/solve` and `POST /v1/solve/stream` — Full extraction → reasoning → verification → governance orchestration pipeline.
