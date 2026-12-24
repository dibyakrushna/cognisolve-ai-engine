# Architecture Overview — Cognisolve AI Engine

## Purpose

**Cognisolve** (`cognisolve-ai-engine`) is an independent, stateless Python 3.12+ FastAPI microservice designed to process mathematical, scientific, reasoning, and general knowledge questions from screenshots and images.

User management, authentication, billing, mobile app logic, and persistent storage are explicitly out of scope and belong to a separate future Spring Boot service.

## Current Status vs Target Architecture

- **Completed (Phases 1–4):** Project skeleton, config, logging/redaction, error handling, `/health`, `/ready`, isolated `GoogleGenAIGeminiProvider` and `OpenAIReasoningProvider` (both lifespan-managed), image validation/preprocessing (PNG/JPEG/WebP, EXIF transposition, auto-resize), structured extraction (`POST /api/v1/extraction` + early SSE `POST /api/v1/extraction/stream`), single-call structured OpenAI reasoning (`POST /api/v1/reasoning`), safe AST-allowlisted SymPy verification (`POST /api/v1/verify`), end-to-end orchestration (`POST /api/v1/solve` + sequenced SSE `POST /api/v1/solve/stream`), and foundational contracts for evaluation, governance, and observability.
- **Early Phase 5 Foundation:** Deterministic extraction evaluation harness (`evals/`, `app/evaluation/runner.py`) using schema-validated JSONL datasets and metrics (no live fixtures, DeepEval, or answer-correctness evaluation yet).
- **Planned (Phase 5–6):** Live DeepEval/Langfuse exporters, runtime governance policy engines, answer-correctness evaluation, and Spring Boot integration.

## Planned Pipeline Flow

```mermaid
flowchart LR
    Client["Client / Spring Boot"] --> API["FastAPI API Layer"]
    API --> Orch["Orchestration"]
    Orch --> Ext["Extraction (Gemini)"]
    Ext --> Reas["Reasoning (OpenAI)"]
    Reas --> Ver["Verification (SymPy / Rules)"]
    Ver --> Eval["Evaluation"]
    Eval --> Gov["Governance (PASS / REVIEW / BLOCK)"]
    Gov --> SSE["SSE Streaming Response"]
    Orch -.-> Obs["Observability (Traces, Tokens, Cost)"]
```

## Module Boundaries

| Module | Responsibility | Phase Status |
| --- | --- | --- |
| `app/core` | `pydantic-settings` config, structured logging & redaction, exceptions | Phase 1 complete |
| `app/api` | FastAPI routers and dependency injection (no business logic) | Health, readiness, extraction, reasoning, verification, and solve complete |
| `app/schemas` | Shared Pydantic v2 request/response/error/SSE contracts | Phase 1, Phase 2 extraction SSE, and Phase 4 solve SSE complete |
| `app/providers` | Vendor-agnostic async ABCs isolating Gemini and OpenAI SDKs | `GeminiProvider` & `OpenAIProvider` complete (lifespan-managed) |
| `app/extraction` | Multimodal OCR, image preprocessing, validation, and extraction service | Phase 2 complete |
| `app/reasoning` | Structured question solving & explanation (OpenAI, single call) | Phase 3 complete |
| `app/verification` | Deterministic math verification (SymPy, AST allowlist) | Phase 3 complete |
| `app/orchestration` | Stage coordination, early stop on uncertain OCR, and sequenced SSE | Phase 4 complete |
| `app/evaluation` & `evals/` | Evaluation contracts and early extraction harness | Contracts (Phase 1) + extraction harness foundation (Phase 5 scope) |
| `app/governance` | Policy engine, guardrails, quality gates, audit decisions | Contracts only (Phase 1; runtime rollout Phase 5) |
| `app/observability` | Trace context, correlation IDs, latency, tokens, cost, Langfuse hook | Contracts only (Phase 1; live exporters Phase 5) |

## Key Engineering Principles

- Strict separation of **extraction**, **reasoning**, **verification**, **evaluation**, and **governance**.
- Provider SDKs remain isolated behind async interfaces with timeouts and controlled retries.
- Stateless execution with no database requirement.
- Sensitive data (API keys, tokens, complete image contents) is never logged.
- Every significant prompt or model change is validated against a regression dataset before release.
