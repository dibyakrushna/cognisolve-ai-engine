# Architecture Overview — Cognisolve AI Engine

## Purpose

**Cognisolve** (`cognisolve-ai-engine`) is an independent, stateless Python 3.12+ FastAPI microservice designed to process mathematical, scientific, reasoning, and general knowledge questions from screenshots and images.

User management, authentication, billing, mobile app logic, and persistent storage are explicitly out of scope and belong to a separate future Spring Boot service.

## Current Status vs Target Architecture

- **Completed (Phase 1, Phase 2 & Phase 3):** Project skeleton, config, logging/redaction, error handling, `/health`, `/ready`, isolated `GoogleGenAIGeminiProvider` and `OpenAIReasoningProvider` (both lifespan-managed), image validation/preprocessing (PNG/JPEG/WebP, EXIF transposition, auto-resize), structured extraction, deterministic extraction validation, `POST /api/v1/extraction`, early extraction-only SSE (`POST /api/v1/extraction/stream`), single-call structured OpenAI reasoning (`POST /api/v1/reasoning`), safe AST-allowlisted SymPy verification (`POST /api/v1/verify`), and foundational contracts for evaluation, governance, and observability.
- **Early Phase 5 Foundation:** Deterministic extraction evaluation harness (`evals/`, `app/evaluation/runner.py`) using schema-validated JSONL datasets and metrics (no live fixtures, DeepEval, or answer-correctness evaluation yet).
- **Planned (Phase 4+):** End-to-end orchestration & full-pipeline SSE (`app/orchestration`), live DeepEval/Langfuse exporters, and runtime governance policy engines.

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
| `app/api` | FastAPI routers and dependency injection (no business logic) | Health, readiness, extraction, reasoning, and verification complete |
| `app/schemas` | Shared Pydantic v2 request/response/error/extraction-SSE contracts | Phase 1 & Phase 2 extraction SSE complete |
| `app/providers` | Vendor-agnostic async ABCs isolating Gemini and OpenAI SDKs | `GeminiProvider` & `OpenAIProvider` complete (lifespan-managed) |
| `app/extraction` | Multimodal OCR, image preprocessing, validation, and extraction service | Phase 2 complete |
| `app/reasoning` | Structured question solving & explanation (OpenAI, single call) | Phase 3 complete |
| `app/verification` | Deterministic math verification (SymPy, AST allowlist) | Phase 3 complete |
| `app/orchestration` | Stage coordination, retries, timeouts, and full-pipeline SSE | Reserved (Phase 4) |
| `app/evaluation` & `evals/` | Evaluation contracts and early extraction harness | Contracts (Phase 1) + extraction harness foundation (Phase 5 scope) |
| `app/governance` | Policy engine, guardrails, quality gates, audit decisions | Contracts only (Phase 1; runtime rollout Phase 5) |
| `app/observability` | Trace context, correlation IDs, latency, tokens, cost, Langfuse hook | Contracts only (Phase 1; live exporters Phase 5) |

## Key Engineering Principles

- Strict separation of **extraction**, **reasoning**, **verification**, **evaluation**, and **governance**.
- Provider SDKs remain isolated behind async interfaces with timeouts and controlled retries.
- Stateless execution with no database requirement.
- Sensitive data (API keys, tokens, complete image contents) is never logged.
- Every significant prompt or model change is validated against a regression dataset before release.
