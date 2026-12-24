# Development Roadmap — Cognisolve AI Engine

This roadmap clearly distinguishes completed foundational work from planned phases. Do not begin a future phase without explicit approval.

## Phase 1 — Foundation & Repository Conventions (Completed)

- [x] `AGENTS.md`, `GEMINI.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `README.md`
- [x] Architecture, strategy, protocol, API contract docs, and initial ADRs
- [x] Centralized `pydantic-settings` configuration and `.env.example`
- [x] Structured JSON/text logging with sensitive-data redaction
- [x] FastAPI app with lifespan, correlation ID middleware, `GET /health`, `GET /ready`
- [x] Abstract provider interfaces (`GeminiProvider`, `OpenAIProvider`)
- [x] Foundational contracts for `app/evaluation`, `app/governance`, and `app/observability`
- [x] `Dockerfile`, `.dockerignore`, and initial `pytest` suite (24 passing tests)

## Phase 2 — Multimodal Extraction (Planned)

- [ ] Concrete Gemini adapter isolated behind `GeminiProvider`
- [ ] Structured extraction schemas preserving operators, fractions, superscripts/subscripts, roots, negative signs, tables, MCQ options, and diagram descriptions
- [ ] Explicit OCR uncertainty reporting (never invent missing MCQ options)
- [ ] Timeouts, controlled retries, and unit/integration tests with mocked responses

## Phase 3 — Reasoning & Deterministic Verification (Planned)

- [ ] Concrete OpenAI adapter isolated behind `OpenAIProvider`
- [ ] Versioned prompts separating interpretation, reasoning, final answer, explanation, and verification metadata
- [ ] SymPy-based deterministic verification for supported mathematical questions
- [ ] Explicit handling of unverifiable or uncertain solutions

## Phase 4 — Orchestration & SSE Streaming (Planned)

- [ ] End-to-end async pipeline orchestration
- [ ] Typed SSE event streaming with deterministic ordering and terminal events
- [ ] Cancellation, timeout, and error event handling
- [ ] Streaming serialization and ordering tests

## Phase 5 — Evaluation, Governance & Observability Rollout (Planned)

- [ ] Ground-truth datasets and regression runner (OCR, math accuracy, answer correctness)
- [ ] Optional DeepEval adapter for LLM-based metrics
- [ ] Policy engine implementations and audit decision export
- [ ] Optional Langfuse trace/cost exporter (credentials remain optional)

## Phase 6 — Service Integration (Future External Scope)

- [ ] Contract verification with separate Spring Boot backend service
- [ ] Production hardening, load testing, and container deployment checks
