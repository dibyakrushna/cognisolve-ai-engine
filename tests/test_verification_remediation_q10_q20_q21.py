"""Adversarial and target regression tests for the three verification remediation fixes:
1. Two-argument logarithm `log(arg, base)` with exact real-domain checks.
2. Bounded substitution-aware numeric exponents (`check_type='substitution'` only).
3. Bounded univariate QQ polynomial real-root proof for denominator nonzero checks.
4. Denominator diagnostic deduplication preserving first-seen order.
"""

import pytest

from app.verification.schemas import VerificationRequest, VerificationStatus
from app.verification.sympy_verifier import (
    UnsafeExpressionError,
    safe_parse_expression,
    verify_math_claim,
)


# ---------------------------------------------------------------------------
# Target end-to-end cases: q10, q20, q21
# ---------------------------------------------------------------------------


def test_target_q10_rational_composition_verified() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="(3*x^2 - 5)/((3*x^2 - 5)^2 + 1)",
            proposed_answer="(3*x^2 - 5)/(9*x^4 - 30*x^2 + 26)",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


def test_target_q20_variable_exponent_substitution_verified() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="(3^x + 48)/(3^x - 8/3) = 9",
            variable="x",
            proposed_answer="2",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


def test_target_q20_wrong_answer_incorrect() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="(3^x + 48)/(3^x - 8/3) = 9",
            variable="x",
            proposed_answer="1",
        )
    )
    assert res.status == VerificationStatus.INCORRECT


def test_target_q21_two_arg_log_verified() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="2*log(a, 2)*210 = 840",
            variable="a",
            proposed_answer="4",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


# ---------------------------------------------------------------------------
# Case 1 — Two-argument logarithm adversarial tests
# ---------------------------------------------------------------------------


def test_two_arg_log_numeric_verified() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="log(4, 2)",
            proposed_answer="2",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


@pytest.mark.parametrize(
    "expr",
    [
        "log(0, 2)",
        "log(-4, 2)",
        "log(4, 1)",
        "log(4, 0)",
        "log(4, -2)",
        "log(a, b)",
        "log(4, 2, 3)",
        "sqrt(4, 2)",
        "sin(1, 2)",
        "log(x=4, base=2)",
        "log(0)",
        "log(-2)",
    ],
)
def test_two_arg_log_invalid_rejected(expr: str) -> None:
    with pytest.raises(UnsafeExpressionError):
        safe_parse_expression(expr)


@pytest.mark.parametrize("bad_val", ["0", "-2", "-4"])
def test_two_arg_log_post_substitution_nonpositive_arg_unverifiable(bad_val: str) -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="2*log(a, 2)*210 = 840",
            variable="a",
            proposed_answer=bad_val,
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


def test_two_arg_log_fractional_base_verified() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="log(8, 1/2)",
            proposed_answer="-3",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


# ---------------------------------------------------------------------------
# Case 2 — Variable exponent substitution adversarial tests
# ---------------------------------------------------------------------------


def test_safe_parse_expression_still_rejects_symbolic_exponent() -> None:
    with pytest.raises(UnsafeExpressionError, match="Non-numeric exponents"):
        safe_parse_expression("3^x")
    with pytest.raises(UnsafeExpressionError, match="Non-numeric exponents"):
        safe_parse_expression("x^x")


@pytest.mark.parametrize(
    "req",
    [
        # Exceeds MAX_EXPONENT_MAGNITUDE (20)
        VerificationRequest(
            check_type="substitution",
            equation="3^x = 9",
            variable="x",
            proposed_answer="25",
        ),
        # Nested tower where inner exponent evaluates to 25 > 20
        VerificationRequest(
            check_type="substitution",
            equation="2^(5^x) = 10",
            variable="x",
            proposed_answer="2",
        ),
        # Missing/ungrounded exponent symbol y
        VerificationRequest(
            check_type="substitution",
            equation="3^x + 2^y = 13",
            variable="x",
            proposed_answer="2",
        ),
        # Zero base with nonpositive exponent
        VerificationRequest(
            check_type="substitution",
            equation="0^x = 0",
            variable="x",
            proposed_answer="-1",
        ),
        # Zero base with zero exponent
        VerificationRequest(
            check_type="substitution",
            equation="0^x = 1",
            variable="x",
            proposed_answer="0",
        ),
        # Substitution value tries to smuggle symbolic exponent
        VerificationRequest(
            check_type="substitution",
            equation="3^x = k",
            variable="x",
            proposed_answer="2",
            substitutions={"k": "2^x"},
        ),
        # Non-substitution equivalence mode still rejects symbolic exponents
        VerificationRequest(
            check_type="equivalence",
            expression="x^x",
            proposed_answer="x^x",
        ),
    ],
)
def test_symbolic_exponent_adversarial_unverifiable(req: VerificationRequest) -> None:
    res = verify_math_claim(req)
    assert res.status == VerificationStatus.UNVERIFIABLE


# ---------------------------------------------------------------------------
# Case 3 — Polynomial denominator nonzero proof & deduplication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expr", "proposed"),
    [
        ("1/(x^2 + 1)", "1/(1 + x^2)"),
        ("1/(x^2 + 2*x + 2)", "1/((x + 1)^2 + 1)"),
        ("(x + 1)/(x^4 + x^2 + 1)", "(1 + x)/(1 + x^2 + x^4)"),
    ],
)
def test_nonzero_univariate_poly_denominator_verified(expr: str, proposed: str) -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression=expr,
            proposed_answer=proposed,
        )
    )
    assert res.status == VerificationStatus.VERIFIED


@pytest.mark.parametrize(
    ("expr", "proposed"),
    [
        ("y/y", "1"),
        ("(t - 2)/(t - 2)", "1"),
        ("1/(x^2 - 2*x + 1)", "1/(x - 1)^2"),  # repeated real root x = 1
        ("1/(x^3 + 1)", "1/(x^3 + 1)"),  # odd degree real root x = -1
        ("1/(x^8 + 1)", "1/(1 + x^8)"),  # exceeds degree <= 6 bound
        ("1/(x^2 + y^2 + 1)", "1/(1 + x^2 + y^2)"),  # multivariate
        ("1/(sin(x)^2 + 1)", "1/(1 + sin(x)^2)"),  # non-polynomial
    ],
)
def test_domain_restricted_or_out_of_bounds_denominators_unverifiable(
    expr: str, proposed: str
) -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression=expr,
            proposed_answer=proposed,
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


def test_duplicate_denominator_diagnostic_deduplicated() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="(x + 1)/(x - 2)",
            proposed_answer="(1 + x)/(x - 2)",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE
    denoms = res.details.get("denominators", [])
    assert denoms == ["x - 2"]
