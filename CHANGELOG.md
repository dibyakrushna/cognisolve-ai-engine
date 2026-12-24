# Changelog

All notable changes to **cognisolve-ai-engine** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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
