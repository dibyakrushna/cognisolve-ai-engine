# Contributing to Cognisolve AI Engine

Thank you for contributing to **cognisolve-ai-engine**.

Before making changes, read [AGENTS.md](AGENTS.md) and [GEMINI.md](GEMINI.md). They define the primary engineering contract and provider integration rules.

## Scope

This repository contains **only** the stateless Cognisolve AI engine. Do **not** add:
- User management, authentication, billing, or mobile business logic (reserved for a separate Spring Boot service).
- Databases or persistence layers without an approved ADR.
- Unnecessary frameworks or direct provider SDK imports in business logic.

## Development Workflow

1. Inspect the existing repository and current development phase.
2. Identify affected modules and explain significant design decisions before large changes.
3. Implement incrementally on a feature branch.
4. Keep changes strictly scoped to the task; do not proceed to a future phase without explicit approval.
5. Add or update unit/integration tests for every change.
6. Run `pytest` and verify no regressions.
7. Update relevant documentation (`README.md`, `CHANGELOG.md`, `docs/`, ADRs) whenever contracts, policies, dependencies, env vars, or streaming events change.

## Code Standards

- Python 3.12+ with full type hints and PEP 8 compliance.
- `async`/`await` for I/O operations.
- Pydantic v2 for structured contracts.
- Dependency injection over hard-coded globals or vendor SDKs.
- No hardcoded API keys or credentials; never log secrets or complete sensitive image contents.

## Pull Request Checklist

- [ ] Matches repository scope and current phase.
- [ ] Follows `AGENTS.md` and `GEMINI.md`.
- [ ] Structured outputs validated with Pydantic v2.
- [ ] New/updated tests pass locally (report actual results).
- [ ] Documentation and `CHANGELOG.md` updated as needed.
- [ ] No secrets, `.env` files, or raw test images containing sensitive data committed.
