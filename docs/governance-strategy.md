# Governance Strategy — Cognisolve AI Engine

Governance is intentionally separate from evaluation. Evaluation measures quality; governance decides whether a result may be released.

## Status

- **Completed (Phase 1):** `GovernanceDecision`, `GuardrailFinding`, `PolicyCheckResult`, `AuditDecision`, `PolicyConfig`, `PolicyRuleConfig`, `QualityGateConfig`, `Guardrail`, `QualityGate`, `ConfiguredQualityGate`, and `PolicyEngine` interfaces.
- **Planned (Phase 2+):** Concrete guardrails, rule evaluators, pipeline enforcement integration, and audit export hooks.

## Release Decisions

| Decision | Meaning |
| --- | --- |
| `PASS` | Output satisfies all configured quality gates and guardrails; safe to release. |
| `REVIEW` | Important information is uncertain, OCR is ambiguous, or score falls in the review band; requires human review or additional validation. |
| `BLOCK` | Critical guardrail failed or quality fell below minimum review threshold; cannot be released. |

## Policy Design Rules

- **Explicit Configuration:** Thresholds (`min_pass_score`, `min_review_score`, `default_decision_on_error`) must be explicitly configured and validated (`min_review_score <= min_pass_score`).
- **No Blind Confidence Trust:** Never automatically approve results solely because an LLM reports high confidence.
- **Explainability:** Every `PolicyCheckResult` and `AuditDecision` must include human-readable reasons and failing guardrail findings.
- **Evaluation vs Execution Separation:** `PolicyEngine.evaluate_policy(...)` is pure/read-only; `PolicyEngine.execute_policy(...)` applies enforcement and produces an `AuditDecision`.
- **Provider Independence:** Governance modules must never depend on Gemini or OpenAI SDKs.
- **Uncertainty Defaults:** Uncertain OCR, missing MCQ options, or unresolvable verification errors should route to `REVIEW` unless a stricter policy specifies `BLOCK`.
