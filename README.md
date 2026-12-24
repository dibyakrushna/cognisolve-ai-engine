# Cognisolve AI Engine (`cognisolve-ai-engine`)

Modular, stateless multimodal AI engine for extracting, solving, verifying, evaluating, and governing mathematical, scientific, reasoning, and general knowledge questions from screenshots and images.

> **Repository Scope:** This repository contains **only** the AI engine. User management, authentication, billing, mobile business logic, and application-level persistence belong to a separate future Spring Boot service.

## Status: Completed vs Planned

### Completed (Phases 1–5)

- Project conventions and documentation: [AGENTS.md](AGENTS.md), [GEMINI.md](GEMINI.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [`docs/`](docs/architecture.md).
- FastAPI foundation with lifespan support, correlation ID middleware (`X-Correlation-ID`), `GET /health`, and `GET /ready`.
- Centralized environment configuration (`pydantic-settings`) and `.env.example`.
- Structured JSON/text logging with automatic redaction of API keys, tokens, secrets, and image/base64 payloads.
- Canonical error response schemas and exception handlers.
- Isolated Google Gemini multimodal provider (`app/providers/gemini.py`) and OpenAI reasoning provider (`app/providers/openai.py`), both lifespan-managed with async calls, timeouts, bounded retries for transient errors, and nullable provider-reported token usage.
- Image validation & preprocessing (`app/extraction/image_processor.py`) for PNG, JPEG, and WebP (magic-byte check, size/dimension bounds, safe decoding, EXIF transposition, aspect-ratio-preserving auto-resize).
- Versioned extraction prompt (`1.0.0`), structured Pydantic v2 schemas, deterministic validation, and extraction endpoints: `POST /api/v1/extraction` and extraction-only SSE `POST /api/v1/extraction/stream`.
- Single-call structured OpenAI reasoning (`app/reasoning/`, prompt `1.0.0`, `POST /api/v1/reasoning`) that explicitly reports `deterministic_verified: false` / `verification_status: "not_verified"`.
- Independent AST-allowlisted, resource-bounded SymPy deterministic verifier (`app/verification/`, `POST /api/v1/verify`) returning `VERIFIED`, `INCORRECT`, or `UNVERIFIABLE`.
- Multi-question, instruction-aware `POST /api/v1/solve` (`MultiQuestionSolveService`): extracts independent questions with per-question MCQ options, supports isolated `extraction_instruction` (Gemini only) and `solving_instruction` + `explanation_level` (`concise` | `standard` | `detailed` | `beginner`, OpenAI only), filters via `question_numbers` (`10,12,13` or `10-12`), solves/verifies/governs each question independently with partial-success support, and keeps `POST /api/v1/solve/stream` (Phase 4 SSE) intact.
- Default runtime governance (`app/governance/engine.py`, `guardrails.py`, `audit.py`): `BLOCK` on SymPy `INCORRECT`, `REVIEW` on applicable `UNVERIFIABLE`, no automatic `REVIEW` when verification is not applicable, and redacted structured-log audit export.
- Stateless observability runtime (`app/observability/telemetry.py`, `cost.py`, `langfuse_adapter.py`): per-request `PipelineTelemetry`, pricing-config-driven `ConfiguredCostTracker` (`None` when unpriced), and optional lazy-import Langfuse adapter.
- Deterministic evaluation harness (`evals/`, `app/evaluation/runner.py`, optional lazy `DeepEvalAdapter`) with extraction, answer-accuracy, and SymPy verification metrics plus `--fail-on-regression`.
- `Dockerfile`, `.dockerignore`, unit/API/stream/eval/verifier/orchestration/governance/observability test suites (`153 passed, 2 deselected` integration), and optional live Gemini/OpenAI integration tests.

### Planned (Not Yet Implemented)

- **Phase 6:** Future Spring Boot backend integration, production hardening, and load testing.

## Documentation

- [Architecture](docs/architecture.md)
- [Development Roadmap](docs/development-roadmap.md)
- [Evaluation Strategy](docs/evaluation-strategy.md)
- [Governance Strategy](docs/governance-strategy.md)
- [Streaming Protocol (SSE)](docs/streaming-protocol.md)
- [API Contracts](docs/api-contracts.md)
- [Architecture Decision Records (ADRs)](docs/adr/README.md)

## Quick Start (Phase 1 Foundation)

### Prerequisites

- Python 3.12+
- Docker (optional, for container builds)

### Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Copy `.env.example` to `.env` if you want to override defaults. No API keys or Langfuse credentials are required to start the Phase 1 foundation.

### Run

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- `GET /health` — liveness probe
- `GET /ready` — readiness probe reporting configuration and optional provider/Langfuse status

### Test

```powershell
# Standard unit/API/SSE tests (no credentials required)
pytest -v

# Optional live Gemini integration test
$env:GEMINI_API_KEY="your-gemini-api-key"
$env:RUN_GEMINI_INTEGRATION="true"
pytest -m integration -v
```

### Evaluation Harness CLI (Early Phase 5 Foundation)

```powershell
# Run deterministic evaluation against precomputed outputs (no API calls)
python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --predictions preds.jsonl

# Compare against a baseline report
python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --predictions preds.jsonl --baseline path\to\baseline.json

# Explicit live Gemini evaluation (opt-in; requires GEMINI_API_KEY)
python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --live
```

See [docs/evaluation-strategy.md](docs/evaluation-strategy.md) for dataset format, normalization rules, and metric details.

### Phase 2 Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | empty | Required for live extraction calls |
| `GEMINI_MODEL` | `gemini-2.5-pro` | Configurable Gemini model identifier |
| `GEMINI_TIMEOUT_SECONDS` | `30.0` | Per-attempt request timeout |
| `GEMINI_MAX_RETRIES` | `2` | Bounded retries for transient failures only |
| `GEMINI_RETRY_BASE_DELAY_SECONDS` | `0.5` | Exponential backoff base delay |
| `GEMINI_TEMPERATURE` | `0.0` | Sampling temperature |
| `EXTRACTION_MAX_UPLOAD_BYTES` | `10485760` | Maximum image upload size (10 MB) |
| `EXTRACTION_MAX_IMAGE_WIDTH` | `4096` | Maximum image width (px) |
| `EXTRACTION_MAX_IMAGE_HEIGHT` | `4096` | Maximum image height (px) |
| `EXTRACTION_MIN_IMAGE_DIMENSION` | `32` | Minimum width/height (px) |
| `EXTRACTION_RESIZE_MAX_DIMENSION` | `2048` | Target max side when auto-resizing |
| `EXTRACTION_ENABLE_AUTO_RESIZE` | `true` | Aspect-ratio-preserving downscale toggle |
| `EXTRACTION_ENABLE_CONDITIONAL_REEXTRACTION` | `false` | Optional second attempt on invalid output (off by default) |
| `EXTRACTION_PROMPT_VERSION` | `1.0.0` | Versioned extraction prompt selector |
| `MODEL_PRICING_JSON` | empty | Optional JSON pricing map (USD per 1M tokens) keyed by `<provider>:<model>` (or `<provider>:*`). Unknown pricing or missing tokens yield `estimated_cost: null` (never fabricated). |

### Docker

```powershell
docker build -t cognisolve-ai-engine:0.1.0 .
docker run --rm -p 8000:8000 cognisolve-ai-engine:0.1.0
```
