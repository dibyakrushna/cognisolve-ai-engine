# Cognisolve AI Engine (`cognisolve-ai-engine`)

Modular, stateless multimodal AI engine for extracting, solving, verifying, evaluating, and governing mathematical, scientific, reasoning, and general knowledge questions from screenshots and images.

> **Repository Scope:** This repository contains **only** the AI engine. User management, authentication, billing, mobile business logic, and application-level persistence belong to a separate future Spring Boot service.

## Status: Completed vs Planned

### Completed (Phase 1 Foundation & Repo Docs)

- Project conventions and documentation: [AGENTS.md](AGENTS.md), [GEMINI.md](GEMINI.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md), and [`docs/`](docs/architecture.md).
- FastAPI foundation with lifespan support, correlation ID middleware (`X-Correlation-ID`), `GET /health`, and `GET /ready`.
- Centralized environment configuration (`pydantic-settings`) and `.env.example`.
- Structured JSON/text logging with automatic redaction of API keys, tokens, secrets, and image/base64 payloads.
- Canonical error response schemas and exception handlers.
- Abstract async provider interfaces for Gemini and OpenAI (no vendor SDKs imported).
- Foundational Pydantic contracts and interfaces for `app/evaluation`, `app/governance`, and `app/observability`.
- `Dockerfile`, `.dockerignore`, and initial `pytest` suite (24 unit tests passing).

### Planned (Not Yet Implemented)

- Concrete Google Gemini multimodal extraction (`app/extraction`).
- Concrete OpenAI reasoning and solving (`app/reasoning`).
- Deterministic SymPy and answer verification (`app/verification`).
- End-to-end orchestration pipeline and SSE progressive streaming (`app/orchestration`).
- Offline/runtime evaluation harness, ground-truth datasets, and DeepEval integration.
- Production governance policies and audit exporters.
- Live Langfuse tracing and cost tracking exporters.
- Future Spring Boot backend integration.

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
pytest -v
```

### Docker

```powershell
docker build -t cognisolve-ai-engine:0.1.0 .
docker run --rm -p 8000:8000 cognisolve-ai-engine:0.1.0
```
