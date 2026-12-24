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

### `POST /api/v1/solve` (Multi-Question & Dual Instruction Channels)
Multipart image upload (`file`: PNG, JPEG, or WebP) with optional form fields:

| Field | Default | Responsibility |
| --- | --- | --- |
| `file` | required | Screenshot image (PNG, JPEG, or WebP) |
| `extraction_instruction` | `null` | Sent **only** to Gemini extraction (never leaked to OpenAI) |
| `solving_instruction` | `null` | Sent **only** to OpenAI reasoning & explanation (never sent to Gemini) |
| `question_numbers` | `null` | Optional filter (`"10,12,13"` or `"10-12"`); omits → solve all extracted questions |
| `explanation_level` | `"standard"` | `concise`, `standard`, `detailed`, or `beginner` |

- **Behavior:** Extracts independent questions (with per-question `mcq_options`), reasons/verifies/governs **each** selected question independently, supports partial success (`partial_success`), and keeps backward-compatible top-level `reasoning`/`verification`/`governance` fields populated when `len(questions) == 1`.
- **Response `200 OK`:** `MultiSolveResponse` (`request_id`, `status`: `completed` | `needs_review` | `partial_success` | `failed`, `extraction`, `questions[]`, `not_found_question_numbers[]`, `governance_summary`, `telemetry`, `usage`, `total_estimated_cost`, `review_reasons`).
- **Errors (`ErrorResponse`):** `400` (invalid image, malformed `question_numbers`, or invalid `explanation_level`), `413`/`415`, `502`, `503` (missing Gemini or OpenAI key), `504`.

#### Example Requests (PowerShell)

```powershell
# A. Solve all detected questions (default behavior)
curl.exe -X POST "http://127.0.0.1:8000/api/v1/solve" -F "file=@page.jpg"

# B. Guide Gemini extraction only
curl.exe -X POST "http://127.0.0.1:8000/api/v1/solve" -F "file=@page.jpg" `
  -F "extraction_instruction=Ignore handwritten annotations and extract questions 10 to 13 only"

# C. Solve selected question numbers
curl.exe -X POST "http://127.0.0.1:8000/api/v1/solve" -F "file=@page.jpg" `
  -F "question_numbers=10,12,13"

# D. Beginner-friendly explanations
curl.exe -X POST "http://127.0.0.1:8000/api/v1/solve" -F "file=@page.jpg" `
  -F "explanation_level=beginner"

# E. Both instruction channels simultaneously
curl.exe -X POST "http://127.0.0.1:8000/api/v1/solve" -F "file=@page.jpg" `
  -F "extraction_instruction=Extract mathematics MCQs only" `
  -F "solving_instruction=Explain why wrong MCQ options are incorrect" `
  -F "question_numbers=10,12" `
  -F "explanation_level=detailed"
```

### `POST /api/v1/solve/stream` (Phase 4)
Same multipart upload contract returning `text/event-stream` emitting monotonically sequenced `SolveStreamEvent` frames (`sequence`, `event`, `request_id`, `timestamp`, `data`) per [streaming-protocol.md](streaming-protocol.md).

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
