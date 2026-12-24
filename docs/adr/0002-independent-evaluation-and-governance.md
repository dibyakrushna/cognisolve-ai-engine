# ADR 0002: Keep Evaluation and Governance Independent

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

Relying directly on LLM self-reported confidence or blending metric calculation with release blocking makes policies hard to audit, test, and evolve.

## Decision

- `app/evaluation` measures quality (deterministic and optional LLM-based metrics, regression comparisons) independently of release decisions.
- `app/governance` evaluates explicit, configurable policies and emits `PASS`, `REVIEW`, or `BLOCK` decisions with explainable reasons and `AuditDecision` records.
- Policy evaluation (`evaluate_policy`) is separated from policy execution (`execute_policy`).

## Consequences

- Policies are reproducible, testable, and independent of specific AI SDKs.
- Model/prompt regressions can be caught offline before deployment and gated at runtime.
