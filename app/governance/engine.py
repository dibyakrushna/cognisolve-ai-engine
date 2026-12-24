"""Concrete runtime PolicyEngine enforcing explicit, explainable release decisions."""

from typing import Any

from app.evaluation.schemas import EvaluationResult
from app.extraction.schemas import ExtractionResponse
from app.governance.config import PolicyConfig, QualityGateConfig
from app.governance.guardrails import evaluate_all_solve_guardrails
from app.governance.interfaces import PolicyEngine, build_audit_decision
from app.governance.schemas import (
    AuditDecision,
    GovernanceDecision,
    GuardrailFinding,
    PolicyCheckResult,
)
from app.reasoning.schemas import ReasoningResponse
from app.verification.schemas import VerificationResult

_PRECEDENCE: dict[GovernanceDecision, int] = {
    GovernanceDecision.PASS: 0,
    GovernanceDecision.REVIEW: 1,
    GovernanceDecision.BLOCK: 2,
}


def default_runtime_policy_config(
    *,
    enabled: bool = True,
    min_pass_score: float = 0.85,
    min_review_score: float = 0.60,
    default_decision_on_error: GovernanceDecision = GovernanceDecision.REVIEW,
) -> PolicyConfig:
    """Create the default Phase 5 runtime governance PolicyConfig."""
    return PolicyConfig(
        policy_version="1.0.0",
        enabled=enabled,
        default_decision_on_error=default_decision_on_error,
        quality_gate=QualityGateConfig(
            enabled=enabled,
            min_pass_score=min_pass_score,
            min_review_score=min_review_score,
            block_on_failed_guardrail=True,
        ),
    )


class RuntimePolicyEngine(PolicyEngine):
    """Stateless runtime PolicyEngine enforcing BLOCK > REVIEW > PASS precedence.

    Never allows an LLM's self-reported confidence alone to authorize PASS.
    """

    def __init__(
        self,
        policy_config: PolicyConfig | None = None,
        *,
        on_incorrect_verification: GovernanceDecision = GovernanceDecision.BLOCK,
        on_unverifiable_applicable: GovernanceDecision = GovernanceDecision.REVIEW,
    ) -> None:
        self._config = policy_config or default_runtime_policy_config()
        self._on_incorrect = on_incorrect_verification
        self._on_unverifiable_applicable = on_unverifiable_applicable

    def _combine(self, findings: list[GuardrailFinding]) -> tuple[GovernanceDecision, list[str]]:
        decision = GovernanceDecision.PASS
        reasons: list[str] = []
        for finding in findings:
            if not finding.passed:
                reasons.append(f"[{finding.guardrail_name}] {finding.reason}")
                if _PRECEDENCE[finding.recommended_decision] > _PRECEDENCE[decision]:
                    decision = finding.recommended_decision
        if not reasons:
            reasons.append("All configured governance guardrails passed.")
        return decision, reasons

    async def evaluate_policy(
        self,
        *,
        content: str,
        evaluation_result: EvaluationResult | None = None,
        context: dict[str, Any] | None = None,
    ) -> PolicyCheckResult:
        """Pure policy evaluation returning decision, explainable reasons, and findings."""
        if not self._config.enabled:
            return PolicyCheckResult(
                decision=GovernanceDecision.PASS,
                reasons=["Runtime governance is disabled by policy configuration."],
                findings=[],
                evaluation_id=evaluation_result.evaluation_id if evaluation_result else None,
                policy_version=self._config.policy_version,
            )

        ctx = context or {}
        extraction: ExtractionResponse | None = ctx.get("extraction")
        reasoning: ReasoningResponse | None = ctx.get("reasoning")
        verification: VerificationResult | None = ctx.get("verification")
        stopped_early = bool(ctx.get("stopped_early", False))

        findings = evaluate_all_solve_guardrails(
            extraction=extraction,
            reasoning=reasoning,
            verification=verification,
            stopped_early=stopped_early,
            incorrect_decision=self._on_incorrect,
            unverifiable_applicable_decision=self._on_unverifiable_applicable,
            context=ctx,
        )
        decision, reasons = self._combine(findings)

        # Optional evaluation score gate (cannot downgrade BLOCK or REVIEW to PASS).
        eval_score: float | None = evaluation_result.overall_score if evaluation_result else None
        if evaluation_result is not None:
            gate = self._config.quality_gate
            if gate.enabled:
                if eval_score is not None and eval_score < gate.min_review_score:
                    reasons.append(
                        f"Evaluation score {eval_score:.3f} is below min_review_score "
                        f"{gate.min_review_score:.3f}."
                    )
                    if _PRECEDENCE[GovernanceDecision.BLOCK] > _PRECEDENCE[decision]:
                        decision = GovernanceDecision.BLOCK
                elif eval_score is not None and eval_score < gate.min_pass_score:
                    reasons.append(
                        f"Evaluation score {eval_score:.3f} is below min_pass_score "
                        f"{gate.min_pass_score:.3f}."
                    )
                    if _PRECEDENCE[GovernanceDecision.REVIEW] > _PRECEDENCE[decision]:
                        decision = GovernanceDecision.REVIEW

        return PolicyCheckResult(
            decision=decision,
            reasons=reasons,
            findings=findings,
            evaluated_score=eval_score,
            evaluation_id=evaluation_result.evaluation_id if evaluation_result else None,
            policy_version=self._config.policy_version,
        )

    async def execute_policy(
        self,
        *,
        check_result: PolicyCheckResult,
        correlation_id: str | None = None,
    ) -> AuditDecision:
        """Convert a PolicyCheckResult into a structured AuditDecision record."""
        return build_audit_decision(
            check_result=check_result,
            correlation_id=correlation_id,
        )
