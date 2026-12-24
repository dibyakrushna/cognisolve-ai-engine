# Development Roadmap — Cognisolve AI Engine

This roadmap clearly distinguishes completed work from planned phases. Do not begin a future phase without explicit approval.

## Phase 1 — Foundation & Repository Conventions (Completed)

- [x] `AGENTS.md`, `GEMINI.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `README.md`
- [x] Architecture, strategy, protocol, API contract docs, and initial ADRs
- [x] Centralized `pydantic-settings` configuration and `.env.example`
- [x] Structured JSON/text logging with sensitive-data redaction
- [x] FastAPI app with lifespan, correlation ID middleware, `GET /health`, `GET /ready`
- [x] Abstract provider interfaces (`GeminiProvider`, `OpenAIProvider`)
- [x] Foundational contracts for `app/evaluation`, `app/governance`, and `app/observability`
- [x] `Dockerfile`, `.dockerignore`, and initial `pytest` suite (24 passing tests)

## Phase 2 — Multimodal Extraction (Completed)

- [x] Concrete Gemini adapter isolated behind `GeminiProvider` (`GoogleGenAIGeminiProvider`, lifespan-managed on `app.state`)
- [x] Structured extraction schemas preserving operators, fractions, superscripts/subscripts, roots, negative signs, tables, MCQ options, and diagram descriptions
- [x] Explicit OCR uncertainty reporting (never invent missing MCQ options)
- [x] Timeouts, controlled retries, safe image processing (EXIF orientation, local size validation, PNG/JPEG/WebP resizing), and unit/API/optional live integration tests
- [x] *Early extraction-only SSE:* `POST /api/v1/extraction/stream` shares `ExtractionService` with `POST /api/v1/extraction` (end-to-end orchestration SSE remains in Phase 4)

## Phase 3 — Reasoning & Deterministic Verification (Completed)

- [x] Concrete OpenAI adapter isolated behind `OpenAIProvider` (`OpenAIReasoningProvider`, lifespan-managed on `app.state`)
- [x] Versioned prompts (`REASONING_PROMPT_VERSION = "1.0.0"`) separating interpretation, reasoning, final answer, explanation, assumptions/ambiguities, and non-authoritative verification metadata in a single structured OpenAI call
- [x] SymPy-based deterministic verification (`app/verification/sympy_verifier.py`) with strict Python AST allowlist and resource bounds (equivalence, equation substitution, numeric comparison)
- [x] Explicit handling of `VERIFIED`, `INCORRECT`, and `UNVERIFIABLE` outcomes, plus independent `POST /api/v1/reasoning` and `POST /api/v1/verify` endpoints

## Phase 4 — Orchestration & SSE Streaming (Completed)

- [x] End-to-end async pipeline orchestration (`app/orchestration/service.py`) reusing `ExtractionService`, `ReasoningService`, and `verify_math_claim` with early stop on invalid/uncertain extraction
- [x] Typed end-to-end SSE event streaming (`SolveStreamEvent` on `POST /api/v1/solve/stream`) with monotonically increasing `sequence` numbering and terminal events (Phase 2 `ExtractionStreamEvent` preserved unchanged)
- [x] Cancellation, timeout, client-disconnect, and error event handling across the full pipeline
- [x] Full-pipeline streaming serialization, ordering, and REST parity tests (`POST /api/v1/solve` and `POST /api/v1/solve/stream`)

## Phase 5 — Evaluation, Governance & Observability Rollout (Planned)

- [x] *Early extraction evaluation foundation:* Deterministic extraction evaluation harness (`evals/`, `app/evaluation/runner.py`) with v1 JSONL dataset schemas, CER/WER/math/MCQ/structural/operational/streaming metrics, and baseline comparison runner
- [ ] Real screenshot fixtures, full ground-truth datasets, and answer-correctness regression runner
- [ ] Optional DeepEval adapter for LLM-based metrics
- [ ] Policy engine implementations and audit decision export
- [ ] Optional Langfuse trace/cost exporter (credentials remain optional)

## Phase 6 — Service Integration (Future External Scope)

- [ ] Contract verification with separate Spring Boot backend service
- [ ] Production hardening, load testing, and container deployment checks
