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
    for bad in ("__import__", "os", "eval", "exec", "globals", "S2400", "foo_1"):
        with pytest.raises(UnsafeExpressionError):
            safe_parse_expression(bad)
