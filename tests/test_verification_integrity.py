"""Verification integrity tests for Q11 named intermediates and Q13 target checks."""

import pytest

from app.verification import (
    UnsafeExpressionError,
    VerificationRequest,
    VerificationStatus,
    safe_parse_expression,
    verify_math_claim,
)


def test_q11_named_intermediate_s24_verifies_900() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225", "S24 = 12*(2*a + 23*d)"],
            target_expression="S24",
            proposed_answer="900",
        )
    )
    assert res.status == VerificationStatus.VERIFIED
    assert res.details["evaluated"] == "900"

    bad = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225", "S_24 = 12*(2*a + 23*d)"],
            target_expression="S_24",
            proposed_answer="950",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT


def test_q13_verifies_target_expression_not_just_equations() -> None:
    ok = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a + (p-1)*d = q", "a + (p+q-1)*d = 0"],
            substitutions={"a": "q + p - 1", "d": "-1"},
            target_expression="a + (q-1)*d",
            proposed_answer="p",
        )
    )
    assert ok.status == VerificationStatus.VERIFIED
    target_checks = [c for c in ok.details["checks"] if c.get("check") == "target_expression"]
    assert len(target_checks) == 1
    assert target_checks[0]["evaluated"] == "p"
    assert target_checks[0]["satisfied"] is True


def test_q13_incorrect_proposed_answer_fails_even_when_equations_hold() -> None:
    bad = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a + (p-1)*d = q", "a + (p+q-1)*d = 0"],
            substitutions={"a": "q + p - 1", "d": "-1"},
            target_expression="a + (q-1)*d",
            proposed_answer="-p",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT
    target_checks = [c for c in bad.details["checks"] if c.get("check") == "target_expression"]
    assert len(target_checks) == 1
    assert target_checks[0]["satisfied"] is False


def test_q13_incorrect_substitution_fails() -> None:
    bad_sub = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a + (p-1)*d = q", "a + (p+q-1)*d = 0"],
            substitutions={"a": "q + p", "d": "-1"},
            target_expression="a + (q-1)*d",
            proposed_answer="p",
        )
    )
    assert bad_sub.status == VerificationStatus.INCORRECT


def test_missing_target_with_free_variables_is_unverifiable() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a + (p-1)*d = q", "a + (p+q-1)*d = 0"],
            proposed_answer="p",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


def test_q11_derived_expression_substitution_verifies_900() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225", "S24 = 12*(2*a + 23*d)"],
            substitutions={"2*a + 23*d": "75", "S24": "900"},
            target_expression="12*(2*a + 23*d)",
            proposed_answer="900",
        )
    )
    assert res.status == VerificationStatus.VERIFIED
    checks = res.details["checks"]
    derived = [c for c in checks if c.get("check") == "derived_expression"]
    assert len(derived) == 1
    assert derived[0]["expression"] == "2*a + 23*d"
    assert derived[0]["evaluated"] == "75"
    assert derived[0]["satisfied"] is True

    target_checks = [c for c in checks if c.get("check") == "target_expression"]
    assert len(target_checks) == 1
    assert target_checks[0]["target"] == "12*(2*a + 23*d)"
    assert target_checks[0]["evaluated"] == "900"
    assert target_checks[0]["proposed"] == "900"
    assert target_checks[0]["satisfied"] is True


def test_q11_derived_expression_invalid_claim_or_answer_fails() -> None:
    bad_claim = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225", "S24 = 12*(2*a + 23*d)"],
            substitutions={"2*a + 23*d": "80", "S24": "900"},
            target_expression="12*(2*a + 23*d)",
            proposed_answer="900",
        )
    )
    assert bad_claim.status == VerificationStatus.INCORRECT

    bad_answer = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225", "S24 = 12*(2*a + 23*d)"],
            substitutions={"2*a + 23*d": "75", "S24": "900"},
            target_expression="12*(2*a + 23*d)",
            proposed_answer="950",
        )
    )
    assert bad_answer.status == VerificationStatus.INCORRECT


def test_q11_expression_injection_in_substitutions_is_rejected() -> None:
    for payload in ("__import__('os').system('echo pwned')", "eval('1+1')", "a.b", "x[0]"):
        res = verify_math_claim(
            VerificationRequest(
                check_type="multi_equation",
                equations=["6*a + 69*d = 225"],
                substitutions={payload: "75"},
                proposed_answer="900",
            )
        )
        assert res.status == VerificationStatus.UNVERIFIABLE


def test_arbitrary_identifiers_remain_blocked() -> None:
    for bad in ("__import__", "os", "eval", "exec", "globals", "S2400", "foo_1", "S_{24}"):
        with pytest.raises(UnsafeExpressionError):
            safe_parse_expression(bad)


def _make_reasoning_response(
    *,
    suggested_check_type: str,
    candidate_equation: str | None = None,
    candidate_expression: str | None = None,
    target_expression: str | None = None,
    equations: list[str] | None = None,
    substitutions: dict[str, str] | None = None,
    variable: str | None = None,
    proposed_value: str | None = None,
) -> "ReasoningResponse":
    from app.reasoning.schemas import (
        ModelVerificationHints,
        ReasoningResponse,
        ReasoningResult,
        ReasoningUsageMetadata,
        SolutionStatus,
    )

    return ReasoningResponse(
        request_id="req-test",
        solution_status=SolutionStatus.SOLVED,
        reasoning=ReasoningResult(
            interpreted_question="Test question",
            proposed_final_answer=proposed_value,
            verification_metadata=ModelVerificationHints(
                suggested_check_type=suggested_check_type,
                candidate_equation=candidate_equation,
                candidate_expression=candidate_expression,
                target_expression=target_expression,
                equations=equations or [],
                substitutions=substitutions or {},
                variable=variable,
                proposed_value=proposed_value,
            ),
        ),
        usage=ReasoningUsageMetadata(
            provider="openai",
            model="test-model",
            prompt_version="1.0.0",
        ),
    )


def test_q11_postman_regression_dispatch_verifies_900_without_s24_symbol() -> None:
    from app.orchestration.service import _build_verification_request

    reasoning = _make_reasoning_response(
        suggested_check_type="substitution",
        candidate_equation="S_{24} = 12*(2a + 23d)",
        equations=["6a + 69d = 225", "2a + 23d = 75"],
        substitutions={"2a + 23d": "75"},
        variable="S_{24}",
        proposed_value="900",
    )
    req = _build_verification_request(reasoning, "req-q11")
    assert req is not None
    assert req.check_type == "multi_equation"
    assert req.target_expression == "12*(2a + 23d)"
    res = verify_math_claim(req)
    assert res.status == VerificationStatus.VERIFIED

    # Original constraint alone (no derived equation or substitution) also proves 900.
    orig_only = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225"],
            target_expression="12*(2*a + 23*d)",
            proposed_answer="900",
        )
    )
    assert orig_only.status == VerificationStatus.VERIFIED

    # Incorrect proposed answer is rejected.
    bad = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6*a + 69*d = 225"],
            target_expression="12*(2*a + 23*d)",
            proposed_answer="950",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT

    # Insufficient constraints return UNVERIFIABLE (never false INCORRECT).
    insufficient = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a + d = 10"],
            target_expression="12*(2*a + 23*d)",
            proposed_answer="900",
        )
    )
    assert insufficient.status == VerificationStatus.UNVERIFIABLE


def test_q13_postman_regression_dispatch_verifies_p_and_handles_nonzero() -> None:
    from app.orchestration.service import _build_verification_request

    reasoning = _make_reasoning_response(
        suggested_check_type="substitution",
        candidate_equation="a + (q - 1)*d",
        equations=["a + (p - 1)*d = q", "a + (p + q - 1)*d = 0", "q != 0"],
        substitutions={"a": "q + p - 1", "d": "-1", "q": "q", "p": "p"},
        proposed_value="p",
    )
    req = _build_verification_request(reasoning, "req-q13")
    assert req is not None
    assert req.check_type == "multi_equation"
    assert req.target_expression == "a + (q - 1)*d"
    assert "q" not in req.substitutions and "p" not in req.substitutions

    res = verify_math_claim(req)
    assert res.status == VerificationStatus.VERIFIED

    # Wrong proposed answer is rejected.
    bad_req = req.model_copy(update={"proposed_answer": "-p"})
    assert verify_math_claim(bad_req).status == VerificationStatus.INCORRECT

    # Bare expression with no equations is never routed into equation-only substitution parsing.
    no_eq_reasoning = _make_reasoning_response(
        suggested_check_type="substitution",
        candidate_equation="a + (q - 1)*d",
        variable="a",
        proposed_value="p",
    )
    assert _build_verification_request(no_eq_reasoning, "req-q13-noeq") is None
