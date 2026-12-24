# Changelog

All notable changes to **cognisolve-ai-engine** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Multi-Question Extraction & Instruction-Aware Solving:**
  - Added optional `question_id`, `question_number`, `extraction_confidence` to `ExtractedQuestion` and introduced `MultiQuestionExtractionPayload` / `MultiQuestionExtractionResult` (`app/extraction/schemas.py`).
  - Added multi-question extraction prompt `2.0.0` (`app/extraction/prompts.py`) keeping MCQ options strictly scoped per question and accepting isolated `extraction_instruction`.
  - Extended `ReasoningService` and `build_reasoning_prompts()` with isolated `solving_instruction` and `explanation_level` (`concise` | `standard` | `detailed` | `beginner`).
  - Implemented `MultiQuestionSolveService` and `MultiSolveResponse` (`app/orchestration/multi_service.py`, `app/orchestration/multi_schemas.py`) with bounded concurrency (`SOLVE_MAX_CONCURRENCY`), independent per-question reasoning/SymPy verification/governance, partial-success handling, request-level `GovernanceSummary`, aggregate usage/cost accounting, and single-question backward-compatible mirrors.
  - Extended `POST /api/v1/solve` with optional multipart fields (`extraction_instruction`, `solving_instruction`, `question_numbers`, `explanation_level`) while preserving `POST /api/v1/solve/stream` unchanged.
  - Added `tests/test_multi_question_solve.py` covering multi-question solving, strict instruction isolation, partial success, independent governance, missing question numbers, and input validation.
- **Phase 5 — Evaluation, Governance & Observability Rollout:**
  - Implemented `RuntimePolicyEngine`, domain guardrails (`app/governance/guardrails.py`), and `StructuredLogAuditExporter` (`app/governance/audit.py`), enabled by default inside `SolveOrchestrationService` (`INCORRECT` → `BLOCK`, applicable `UNVERIFIABLE` → `REVIEW`, non-applicable → no automatic `REVIEW`).
  - Added stateless `PipelineTelemetry`, `StageTelemetry`, pricing-config-driven `ConfiguredCostTracker`, and optional lazy-import `LangfuseAdapter` (`app/observability/`).
  - Added `evals/metrics/answer_accuracy.py`, `evals/metrics/verification_metrics.py`, `evals/runners/solve_runner.py`, optional lazy-import `DeepEvalAdapter`, and `--fail-on-regression` exit code in `app/evaluation/runner.py`.
  - Preserved Phase 4 `SolveStreamEvent` / `SolveEventName` contracts unchanged (no `governance_completed` event added); added optional `governance` and `telemetry` fields to `SolveResponse`.
  - Added Phase 5 tests (`153 passed, 2 deselected`).
  - Updated `docs/development-roadmap.md`, `docs/architecture.md`, `docs/governance-strategy.md`, `docs/evaluation-strategy.md`, and `README.md`.
- **Phase 4 — Orchestration & SSE Streaming:**
  - Added `SolveEventName`, `TERMINAL_SOLVE_EVENTS`, and `SolveStreamEvent` with monotonic `sequence` numbering in `app/schemas/streaming.py` (preserving Phase 2 `ExtractionStreamEvent` unchanged).
  - Implemented stateless `SolveOrchestrationService`, `SolveResponse`, and `SolveUsageSummary` under `app/orchestration/` reusing `ExtractionService`, `ReasoningService`, and `verify_math_claim`.
  - Early-stop default before OpenAI when extraction is invalid, empty, or `needs_review` (`reasoning=None`, `verification=None`, `stopped_early=True`).
  - Added `POST /api/v1/solve` and `POST /api/v1/solve/stream` (`app/api/routes/solve.py`) wired via DI (`provide_solve_service`).
  - Added comprehensive orchestration and API tests (`137 passed, 2 deselected`).
  - Updated `docs/development-roadmap.md`, `docs/architecture.md`, `docs/api-contracts.md`, `docs/streaming-protocol.md`, `docs/adr/0003-sse-typed-streaming-protocol.md`, and `README.md`.
- **Phase 3 — Reasoning & Deterministic Verification:**
  - `OpenAIReasoningProvider` using official `openai.AsyncOpenAI` SDK with timeouts, bounded transient retries, nullable usage metadata, and lifespan management on `app.state.openai_provider` (`app/providers/openai.py`).
  - Separate reasoning Pydantic v2 contracts and versioned prompt `1.0.0` (`app/reasoning/schemas.py`, `app/reasoning/prompts.py`, `app/reasoning/service.py`) executing a single structured OpenAI call per request and explicitly returning `deterministic_verified: false` / `verification_status: "not_verified"`.
  - Safe, AST-allowlisted, resource-bounded SymPy deterministic verifier (`app/verification/schemas.py`, `app/verification/sympy_verifier.py`) supporting equivalence, equation substitution, and numeric comparison with `VERIFIED`, `INCORRECT`, and `UNVERIFIABLE` outcomes.
  - Independent REST endpoints `POST /api/v1/reasoning` and `POST /api/v1/verify` (`app/api/routes/reasoning.py`).
  - Added tests covering OpenAI provider, reasoning service, SymPy verification/security limits, API routes, and optional live OpenAI integration (`125 passed, 2 deselected`).
  - Updated `docs/development-roadmap.md`, `docs/architecture.md`, `docs/api-contracts.md`, `README.md`, and `.env.example`.

### Fixed
- **Phase 2 Audit Reconciliation & Fixes:**
  - Managed `GoogleGenAIGeminiProvider` lifecycle on `app.state` inside FastAPI `lifespan()` with graceful `close()` on shutdown and reuse across requests.
  - Applied `ImageOps.exif_transpose()` for JPEG EXIF orientation before resizing/encoding.
  - Removed mutation of global `Image.MAX_IMAGE_PIXELS` in `app/extraction/image_processor.py` and validated pixel bounds locally before decoding.
  - Tightened Gemini transient-error classification to avoid retrying non-transient messages mentioning `"internal"`.
  - Added tests for `needs_review`, `503` (missing API key), `502` (auth/invalid JSON), `400` (empty/corrupt image), lifespan provider cleanup, conditional re-extraction token/retry accumulation and single-retry cap, WebP/JPEG resizing, RGBA-to-RGB JPEG conversion, and EXIF orientation (`91 passed, 1 deselected`).
  - Reconciled `docs/development-roadmap.md`, `docs/architecture.md`, `README.md`, and `docs/adr/0003-sse-typed-streaming-protocol.md` with the authoritative six-phase roadmap (extraction-only SSE delivered early in Phase 2; orchestration SSE in Phase 4; `evals/` harness aligned as early Phase 5 foundation).

### Added
- **Extraction Evaluation Harness (early Phase 5 foundation; originally logged as Phase 3):**
  - Versioned immutable JSONL datasets (`evals/datasets/v1/*.jsonl`) and config (`evals/configs/evaluation.yaml`).
  - Deterministic metrics under `evals/metrics/`: CER/WER/Exact/Normalized Match, math symbol accuracy & safe AST matching, MCQ accuracy, structural/uncertainty accuracy, operational telemetry, and SSE streaming validation.
  - Dataset & regression benchmark runners (`evals/runners/dataset_runner.py`, `evals/runners/benchmark_runner.py`) with timestamped non-overwriting JSON reports.
  - CLI runner (`python -m app.evaluation.runner`) supporting filters, limits, precomputed predictions, baseline comparison, and opt-in `--live` execution.
  - Updated `docs/evaluation-strategy.md`, `README.md`, and added evaluation unit tests.
- **Phase 2 — Gemini Multimodal Extraction Engine:**
  - `GoogleGenAIGeminiProvider` using official `google-genai` SDK with async calls, timeouts, bounded transient retries, and nullable token usage metadata (`app/providers/gemini.py`).
  - Image signature validation, safe Pillow decoding, dimension bounds, and aspect-ratio-preserving auto-resizing for PNG/JPEG/WebP (`app/extraction/image_processor.py`).
  - Versioned extraction prompt (`EXTRACTION_PROMPT_VERSION = "1.0.0"`) with untrusted-image prompt-injection defense (`app/extraction/prompts.py`).
  - Structured extraction schemas and deterministic validator (`app/extraction/schemas.py`, `app/extraction/validator.py`).
  - Shared `ExtractionService` with optional conditional re-extraction (disabled by default).
  - Typed SSE streaming schemas (`app/schemas/streaming.py`) and endpoints `POST /api/v1/extraction` & `POST /api/v1/extraction/stream`.
  - Unit, API, SSE streaming, and optional live Gemini integration tests.
  - Updated `README.md`, `docs/streaming-protocol.md`, `docs/api-contracts.md`, and `.env.example`.
- Repository documentation suite:
  - `CONTRIBUTING.md`, `CHANGELOG.md`
  - `docs/architecture.md`
  - `docs/development-roadmap.md`
  - `docs/evaluation-strategy.md`
  - `docs/governance-strategy.md`
  - `docs/streaming-protocol.md`
  - `docs/api-contracts.md`
  - Initial ADRs under `docs/adr/` (`0001`–`0004`).
- Preserved engineering conventions in `AGENTS.md`, `GEMINI.md`, and updated `.gitignore`.

## [0.1.0] - 2026-12-24

### Added
- Phase 1 foundation scaffold:
  - Centralized `pydantic-settings` configuration (`app/core/config.py`) and `.env.example`.
  - Structured JSON/text logging with sensitive-data redaction (`app/core/logging.py`).
  - Canonical exception hierarchy and error envelope (`app/core/exceptions.py`, `app/schemas/errors.py`).
  - FastAPI application with lifespan hooks, correlation ID middleware, `GET /health`, and `GET /ready`.
  - Abstract vendor-agnostic provider interfaces (`app/providers/`).
  - Foundational contracts for `app/evaluation`, `app/governance`, and `app/observability`.
  - Reserved packages for `app/extraction`, `app/reasoning`, `app/verification`, and `app/orchestration`.
  - `Dockerfile`, `.dockerignore`, and initial `pytest` suite (24 passing unit tests).
