# AGENTS.md — Cognisolve AI Engine

## 1. Project Overview

Cognisolve is a modular, multimodal AI question-solving engine.

It processes mathematical, scientific, reasoning, and general knowledge questions from screenshots and images.

The system uses:
- Google Gemini for multimodal image understanding and extraction.
- OpenAI for reasoning and question solving.
- SymPy for supported mathematical verification.
- FastAPI for API delivery.
- Server-Sent Events (SSE) for progressive streaming.
- An independent evaluation and governance framework.

This repository contains ONLY the AI engine.

User management, authentication, mobile application business logic, and application-level persistence belong to a separate future Spring Boot service.

## 2. Core Engineering Principles

- Prefer simple, modular, maintainable architecture.
- Use Python 3.12+.
- Use async/await for I/O operations.
- Use Pydantic v2 for structured contracts.
- Use dependency injection where appropriate.
- Follow SOLID principles without unnecessary abstraction.
- Use type hints throughout.
- Follow PEP 8.
- Keep provider-specific implementations isolated.
- Never hardcode credentials.
- Do not introduce unnecessary dependencies.
- Do not introduce a database without an approved requirement.

## 3. Architecture Boundaries

Maintain independent modules for:

- Core configuration and infrastructure.
- Provider integrations.
- Multimodal extraction.
- Question reasoning.
- Answer verification.
- Agent orchestration.
- Streaming.
- Evaluation.
- Governance.
- Observability.
- API contracts.

Do not place business logic inside API route handlers.

Do not tightly couple the pipeline to Gemini or OpenAI SDKs.

## 4. AI Processing Principles

- Preserve the original meaning of extracted questions.
- Never silently modify mathematical notation.
- Treat uncertain OCR as a validation issue.
- Never invent missing MCQ options.
- Separate question extraction from question solving.
- Separate solving from answer verification.
- Return REVIEW when important information is uncertain.
- Use deterministic verification whenever technically possible.

## 5. Streaming Principles

- Use SSE for progressive communication.
- Use typed event schemas.
- Maintain deterministic event ordering.
- Include request correlation IDs.
- Support explicit error and cancellation events.
- Do not expose malformed partial JSON.
- Emit a terminal event for every completed or failed stream.
- Avoid blocking the event loop.

## 6. Evaluation Principles

Evaluation is a first-class architectural component.

Support:
- Offline evaluation.
- Runtime evaluation.
- Ground-truth datasets.
- OCR metrics.
- Mathematical expression accuracy.
- Answer correctness.
- Regression testing.
- LLM-based evaluation where appropriate.

Every significant prompt or model change must be evaluated against a regression dataset.

## 7. Governance Principles

Governance must be independent from evaluation.

Use explicit decisions:
- PASS
- REVIEW
- BLOCK

Do not rely exclusively on model confidence.

Every release decision must have an explainable reason.

Policies must be configurable and testable.

## 8. Observability Principles

Track:
- Request IDs.
- Pipeline stages.
- Model and prompt versions.
- Latency.
- Token usage.
- Estimated provider costs.
- Errors and retries.
- Governance decisions.

Never log API keys, credentials, or complete sensitive image contents.

## 9. Testing Requirements

- Write tests for new functionality.
- Maintain unit and integration tests.
- Add regression tests for bug fixes.
- Test failure and timeout scenarios.
- Test SSE event ordering and serialization.
- Test governance decisions.
- Validate all structured output using Pydantic.

Never claim tests passed unless they were actually executed.

## 10. Change Management

Before implementing a major feature:

1. Understand the existing architecture.
2. Identify affected modules.
3. Explain significant design decisions.
4. Implement incrementally.
5. Add or update tests.
6. Run relevant validation.
7. Update documentation.

Do not rewrite unrelated modules without justification.

Do not proceed to a future development phase unless explicitly requested.

## 11. Documentation

Update relevant documentation when:
- An API contract changes.
- An architectural decision changes.
- A new dependency is introduced.
- A new environment variable is added.
- A governance policy changes.
- A streaming event changes.

## 12. Current Development Scope

The current scope is the independent AI engine.

Spring Boot integration is a future phase.

Do not implement user management, authentication, billing, or mobile application functionality in this repository.
