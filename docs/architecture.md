# Architecture Overview — Cognisolve AI Engine

## Purpose

**Cognisolve** (`cognisolve-ai-engine`) is an independent, stateless Python 3.12+ FastAPI microservice designed to process mathematical, scientific, reasoning, and general knowledge questions from screenshots and images.

User management, authentication, billing, mobile app logic, and persistent storage are explicitly out of scope and belong to a separate future Spring Boot service.

## Current Status vs Target Architecture

- **Completed (Phase 1):** Project skeleton, config, logging/redaction, error handling, `/health`, `/ready`, abstract provider interfaces, and foundational contracts for evaluation, governance, and observability.
- **Planned (Phase 2+):** Concrete Gemini extraction, OpenAI reasoning, SymPy verification, orchestration, SSE streaming, DeepEval/regression harness, and live Langfuse telemetry.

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
| `app/core` | `pydantic-settings` config, structured logging & redaction, exceptions | Foundation complete |
| `app/api` | FastAPI routers and dependency injection (no business logic) | Health/readiness complete |
| `app/schemas` | Shared Pydantic v2 request/response/error contracts | Foundation complete |
| `app/providers` | Vendor-agnostic async ABCs isolating Gemini and OpenAI SDKs | Interfaces complete |
| `app/extraction` | Multimodal OCR & visual understanding (Gemini) | Reserved |
| `app/reasoning` | Structured question solving & explanation (OpenAI) | Reserved |
| `app/verification` | Deterministic math verification (SymPy) & consistency checks | Reserved |
| `app/orchestration` | Stage coordination, retries, timeouts, and SSE streaming | Reserved |
| `app/evaluation` | Offline/runtime evaluation, metrics, datasets, regression | Contracts complete |
| `app/governance` | Policy engine, guardrails, quality gates, audit decisions | Contracts complete |
| `app/observability` | Trace context, correlation IDs, latency, tokens, cost, Langfuse hook | Contracts complete |

## Key Engineering Principles

- Strict separation of **extraction**, **reasoning**, **verification**, **evaluation**, and **governance**.
- Provider SDKs remain isolated behind async interfaces with timeouts and controlled retries.
- Stateless execution with no database requirement.
- Sensitive data (API keys, tokens, complete image contents) is never logged.
- Every significant prompt or model change is validated against a regression dataset before release.
