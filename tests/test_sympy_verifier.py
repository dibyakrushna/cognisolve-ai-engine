"""Unit and security tests for the safe SymPy deterministic verifier."""

import pytest

from app.verification import (
    UnsafeExpressionError,
    VerificationRequest,
    VerificationStatus,
    safe_parse_expression,
    verify_math_claim,
)


def test_verify_algebraic_equivalence_verified() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="(x + 1)^2",
            proposed_answer="x^2 + 2*x + 1",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


def test_verify_algebraic_equivalence_incorrect() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="(x + 1)^2",
            proposed_answer="x^2 + 1",
        )
    )
    assert res.status == VerificationStatus.INCORRECT


def test_verify_equation_substitution_verified_and_incorrect() -> None:
    ok = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="2*x - 5 = 11",
            variable="x",
            proposed_answer="8",
        )
    )
    assert ok.status == VerificationStatus.VERIFIED

    bad = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="2*x - 5 = 11",
            variable="x",
            proposed_answer="7",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT


def test_verify_numeric_comparison_verified_and_incorrect() -> None:
    ok = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="sqrt(16) + 3^2",
            proposed_answer="13",
        )
    )
    assert ok.status == VerificationStatus.VERIFIED

    bad = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="1/3",
            proposed_answer="0.5",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT


def test_verify_unsupported_latex_returns_unverifiable() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression=r"\int_0^1 x^2 dx",
            proposed_answer="1/3",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "().__class__.__bases__[0]",
        "open('/etc/passwd')",
        "eval('1+1')",
        "x[0]",
        "a.b",
        "9**999",
        "10**100",
        "12345678901234567890",
        "1+" * 40 + "1",
    ],
)
def test_security_blocks_arbitrary_code_and_expensive_expressions(malicious_expr: str) -> None:
    with pytest.raises(UnsafeExpressionError):
        safe_parse_expression(malicious_expr)

    res = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression=malicious_expr,
            proposed_answer="1",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


def test_numeric_check_rejects_free_variables_as_unverifiable() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="x + 1",
            proposed_answer="2",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE
