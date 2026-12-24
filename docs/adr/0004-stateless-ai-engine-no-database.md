# ADR 0004: Keep the AI Engine Stateless With No Database

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

User accounts, authentication, billing, and application-level persistence belong to a separate future Spring Boot service. Adding a database to the AI engine prematurely increases operational complexity and blurs service boundaries.

## Decision

Keep `cognisolve-ai-engine` stateless with no database dependency in Phase 1+. Evaluation datasets use versioned file/fixture loaders via `DatasetLoader`, and observability hooks remain optional and non-blocking.

## Consequences

- Simple horizontal scaling and container startup with zero external infrastructure required.
- Any future persistence requirement must be justified via a new approved ADR.
