"""Governance interfaces separating policy evaluation from policy execution."""

from abc import ABC, abstractmethod
from typing import Any
from uuid import uuid4

from app.evaluation.schemas import EvaluationResult
from app.governance.config import PolicyConfig
from app.governance.schemas import (
    AuditDecision,
    GovernanceDecision,
    GuardrailFinding,
    PolicyCheckResult,
)


class Guardrail(ABC):
    """Contract for a provider-independent safety or quality guardrail."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique guardrail identifier."""

    @abstractmethod
    async def check(
        self,
        *,
        content: str,
        context: dict[str, Any] | None = None,
    ) -> GuardrailFinding:
        """Inspect content and emit a GuardrailFinding."""


class QualityGate(ABC):
    """Interface that maps explicit policy thresholds and findings to a decision."""

    @abstractmethod
    def evaluate(
        self,
        *,
        score: float | None,
        findings: list[GuardrailFinding],
        evaluation_result: EvaluationResult | None = None,
    ) -> PolicyCheckResult:
        """Evaluate release readiness strictly from configured policy thresholds."""


class ConfiguredQualityGate(QualityGate):
    """Stateless quality gate driven purely by explicit PolicyConfig thresholds."""

    def __init__(self, policy_config: PolicyConfig) -> None:
        self._config = policy_config

    def evaluate(
        self,
        *,
        score: float | None,
        findings: list[GuardrailFinding],
        evaluation_result: EvaluationResult | None = None,
    ) -> PolicyCheckResult:
        gate_cfg = self._config.quality_gate
        effective_score = evaluation_result.overall_score if evaluation_result else score
        eval_id = evaluation_result.evaluation_id if evaluation_result else None

        if not self._config.enabled or not gate_cfg.enabled:
            return PolicyCheckResult(
                decision=GovernanceDecision.PASS,
                reasons=["Governance quality gate is disabled by configuration."],
                findings=findings,
                evaluated_score=effective_score,
                evaluation_id=eval_id,
                policy_version=self._config.policy_version,
            )

        reasons: list[str] = []
        decision = GovernanceDecision.PASS

        failed_findings = [f for f in findings if not f.passed]
        if failed_findings:
            for finding in failed_findings:
                reasons.append(f"Guardrail '{finding.guardrail_name}' failed: {finding.reason}")
                if (
                    gate_cfg.block_on_failed_guardrail
                    and finding.recommended_decision == GovernanceDecision.BLOCK
                ):
                    decision = GovernanceDecision.BLOCK
                elif decision != GovernanceDecision.BLOCK:
                    decision = GovernanceDecision.REVIEW

        if decision != GovernanceDecision.BLOCK:
            if effective_score is None:
                reasons.append("No evaluation score provided; defaulting per policy error rule.")
                decision = self._config.default_decision_on_error
            elif effective_score < gate_cfg.min_review_score:
                reasons.append(
                    f"Score {effective_score:.3f} is below min_review_score "
                    f"{gate_cfg.min_review_score:.3f}."
                )
                decision = GovernanceDecision.BLOCK
            elif effective_score < gate_cfg.min_pass_score:
                reasons.append(
                    f"Score {effective_score:.3f} is below min_pass_score "
                    f"{gate_cfg.min_pass_score:.3f}."
                )
                decision = GovernanceDecision.REVIEW
            elif not failed_findings:
                reasons.append("All configured policy thresholds and guardrails passed.")

        return PolicyCheckResult(
            decision=decision,
            reasons=reasons,
            findings=findings,
            evaluated_score=effective_score,
            evaluation_id=eval_id,
            policy_version=self._config.policy_version,
        )


class PolicyEngine(ABC):
    """Contract separating policy evaluation (pure) from policy execution (side-effecting)."""

    @abstractmethod
    async def evaluate_policy(
        self,
        *,
        content: str,
        evaluation_result: EvaluationResult | None = None,
        context: dict[str, Any] | None = None,
    ) -> PolicyCheckResult:
        """Evaluate guardrails and quality gates without applying enforcement actions."""

    @abstractmethod
    async def execute_policy(
        self,
        *,
        check_result: PolicyCheckResult,
        correlation_id: str | None = None,
    ) -> AuditDecision:
        """Execute/record the enforcement outcome and emit an AuditDecision."""


def build_audit_decision(
    *,
    check_result: PolicyCheckResult,
    correlation_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> AuditDecision:
    """Create a structured AuditDecision from a PolicyCheckResult."""
    return AuditDecision(
        audit_id=f"aud_{uuid4().hex}",
        policy_version=check_result.policy_version,
        decision=check_result.decision,
        reasons=check_result.reasons,
        findings=check_result.findings,
        evaluation_id=check_result.evaluation_id,
        correlation_id=correlation_id,
        metadata=metadata or {},
    )
