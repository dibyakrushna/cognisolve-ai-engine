"""Tests for governance policy configuration and PASS / REVIEW / BLOCK decisions."""

from pydantic import ValidationError
import pytest

from app.governance import (
    ConfiguredQualityGate,
    GovernanceDecision,
    GuardrailFinding,
    PolicyConfig,
    QualityGateConfig,
    build_audit_decision,
)


def _policy(min_pass: float = 0.85, min_review: float = 0.60) -> PolicyConfig:
    return PolicyConfig(
        policy_version="1.0.0",
        enabled=True,
        default_decision_on_error=GovernanceDecision.REVIEW,
        quality_gate=QualityGateConfig(
            enabled=True,
            min_pass_score=min_pass,
            min_review_score=min_review,
            block_on_failed_guardrail=True,
        ),
    )


def test_policy_config_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValidationError):
        QualityGateConfig(min_pass_score=0.5, min_review_score=0.7)


def test_quality_gate_pass_decision() -> None:
    gate = ConfiguredQualityGate(_policy())
    result = gate.evaluate(score=0.92, findings=[])
    assert result.decision == GovernanceDecision.PASS


def test_quality_gate_review_decision_between_thresholds() -> None:
    gate = ConfiguredQualityGate(_policy())
    result = gate.evaluate(score=0.72, findings=[])
    assert result.decision == GovernanceDecision.REVIEW


def test_quality_gate_block_decision_below_review_threshold() -> None:
    gate = ConfiguredQualityGate(_policy())
    result = gate.evaluate(score=0.40, findings=[])
    assert result.decision == GovernanceDecision.BLOCK


def test_quality_gate_block_decision_on_critical_guardrail() -> None:
    gate = ConfiguredQualityGate(_policy())
    finding = GuardrailFinding(
        guardrail_name="unsafe_content",
        passed=False,
        recommended_decision=GovernanceDecision.BLOCK,
        reason="Disallowed content detected.",
    )
    result = gate.evaluate(score=0.99, findings=[finding])
    assert result.decision == GovernanceDecision.BLOCK


def test_audit_decision_built_from_check_result() -> None:
    gate = ConfiguredQualityGate(_policy())
    check = gate.evaluate(score=0.90, findings=[])
    audit = build_audit_decision(check_result=check, correlation_id="corr-audit-1")
    assert audit.audit_id.startswith("aud_")
    assert audit.decision == GovernanceDecision.PASS
    assert audit.correlation_id == "corr-audit-1"
