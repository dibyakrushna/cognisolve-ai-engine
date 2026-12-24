"""Regression tests for Q14, Q16, Q18, and Q19 verification defects."""

from app.verification import (
    VerificationMethod,
    VerificationRequest,
    VerificationStatus,
    verify_math_claim,
)


def test_q14_substitution_with_known_constants_verifies_25() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="a + (n - 1)*d = 124",
            variable="n",
            substitutions={"a": "4", "d": "5"},
            proposed_answer="25",
        )
    )
    assert res.status == VerificationStatus.VERIFIED
    assert res.method == VerificationMethod.SYMPY_SUBSTITUTION
    assert res.details["applied_substitutions"] == {"a": "4", "d": "5"}


def test_q14_wrong_n_returns_incorrect() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="a + (n - 1)*d = 124",
            variable="n",
            substitutions={"a": "4", "d": "5"},
            proposed_answer="24",
        )
    )
    assert res.status == VerificationStatus.INCORRECT


def test_q14_missing_constants_returns_unverifiable_not_incorrect() -> None:
    res_missing_both = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="a + (n - 1)*d = 124",
            variable="n",
            proposed_answer="25",
        )
    )
    assert res_missing_both.status == VerificationStatus.UNVERIFIABLE
    assert set(res_missing_both.details["unresolved_symbols"]) == {"a", "d"}

    res_missing_d = verify_math_claim(
        VerificationRequest(
            check_type="substitution",
            equation="a + (n - 1)*d = 124",
            variable="n",
            substitutions={"a": "4"},
            proposed_answer="25",
        )
    )
    assert res_missing_d.status == VerificationStatus.UNVERIFIABLE
    assert res_missing_d.details["unresolved_symbols"] == ["d"]


def test_q16_closed_form_arithmetic_series_verifies_867() -> None:
    ok = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="17/2*(3 + 99)",
            proposed_answer="867",
        )
    )
    assert ok.status == VerificationStatus.VERIFIED

    bad = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="17/2*(3 + 99)",
            proposed_answer="865",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT


def test_q16_list_comprehension_remains_rejected() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="numeric",
            expression="sum([3 + 6*k for k in range(17)])",
            proposed_answer="867",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


def test_q18_progression_classifies_terms_as_ap() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            sequence_terms=["1/(a*b*c)", "1/(a*b*d)", "1/(a*c*d)", "1/(b*c*d)"],
            equations=["b - a = c - b", "c - b = d - c"],
            positive_symbols=["a", "b", "c", "d"],
            proposed_answer="A.P.",
        )
    )
    assert res.status == VerificationStatus.VERIFIED
    assert res.method == VerificationMethod.SYMPY_PROGRESSION
    assert res.details["is_ap"] is True


def test_q18_wrong_gp_and_none_claims_return_incorrect() -> None:
    gp = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            sequence_terms=["1/(a*b*c)", "1/(a*b*d)", "1/(a*c*d)", "1/(b*c*d)"],
            equations=["b - a = c - b", "c - b = d - c"],
            positive_symbols=["a", "b", "c", "d"],
            proposed_answer="G.P.",
        )
    )
    assert gp.status == VerificationStatus.INCORRECT

    none_claim = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            sequence_terms=["1/(a*b*c)", "1/(a*b*d)", "1/(a*c*d)", "1/(b*c*d)"],
            equations=["b - a = c - b", "c - b = d - c"],
            positive_symbols=["a", "b", "c", "d"],
            proposed_answer="none of these",
        )
    )
    assert none_claim.status == VerificationStatus.INCORRECT


def test_q18_parameterization_equations_alone_cannot_verify_classification() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["b = a + r", "c = a + 2*r", "d = a + 3*r"],
            substitutions={"a": "1", "r": "1", "b": "2", "c": "3", "d": "4"},
            proposed_answer="none of these",
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE


def test_q18_missing_positivity_or_zero_denominator_returns_unverifiable() -> None:
    missing_pos = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            sequence_terms=["1/(a*b*c)", "1/(a*b*d)", "1/(a*c*d)", "1/(b*c*d)"],
            equations=["b - a = c - b", "c - b = d - c"],
            proposed_answer="A.P.",
        )
    )
    assert missing_pos.status == VerificationStatus.UNVERIFIABLE
    assert missing_pos.details["conditional"] is True

    zero_denom = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            sequence_terms=["1/(a*b*c)", "1/(a*b*d)", "1/(a*c*d)", "1/(b*c*d)"],
            equations=["b - a = c - b", "c - b = d - c"],
            substitutions={"a": "0", "b": "1", "c": "2", "d": "3"},
            proposed_answer="A.P.",
        )
    )
    assert zero_denom.status == VerificationStatus.UNVERIFIABLE
    assert zero_denom.details["reason_code"] == "zero_denominator"


def test_q19_symbolic_ratio_does_not_silently_cancel_potentially_zero_denominator() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="((3*n/2)*(2*a + (3*n - 1)*d)) / ((n/2)*(2*a + (3*n - 1)*d))",
            proposed_answer="3",
            positive_symbols=["n"],
        )
    )
    assert res.status == VerificationStatus.UNVERIFIABLE
    assert res.details["conditional"] is True
    assert res.details["conditional_match"] is True


def test_q19_zero_denominator_and_constant_ratio_handling() -> None:
    zero_res = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="x / (x - x)",
            proposed_answer="1",
        )
    )
    assert zero_res.status == VerificationStatus.UNVERIFIABLE

    const_ok = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="(6*3) / 6",
            proposed_answer="3",
        )
    )
    assert const_ok.status == VerificationStatus.VERIFIED


def test_q18_comma_separated_terms_parsed_individually_and_malformed_rejected() -> None:
    ok = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            expression="1/(a*b*c), 1/(a*b*d), 1/(a*c*d), 1/(b*c*d)",
            equations=["b - a = c - b", "c - b = d - c"],
            positive_symbols=["a", "b", "c", "d"],
            proposed_answer="A.P.",
        )
    )
    assert ok.status == VerificationStatus.VERIFIED
    assert ok.details["is_ap"] is True

    malformed = verify_math_claim(
        VerificationRequest(
            check_type="progression",
            sequence_terms=["1/(a*b*c)", "eval('1')", "1/(a*c*d)", "1/(b*c*d)"],
            equations=["b - a = c - b", "c - b = d - c"],
            positive_symbols=["a", "b", "c", "d"],
            proposed_answer="A.P.",
        )
    )
    assert malformed.status == VerificationStatus.UNVERIFIABLE


def test_q19_square_brackets_normalized_and_explicit_nonzero_verifies() -> None:
    paren_ok = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="(3*n/2*(2*a + (3*n - 1)*d)) / (n/2*(2*a + (3*n - 1)*d))",
            equations=["2*a + (3*n - 1)*d != 0"],
            positive_symbols=["n"],
            proposed_answer="3",
        )
    )
    assert paren_ok.status == VerificationStatus.VERIFIED

    bracket_ok = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="[3*n/2*(2*a+(3*n-1)*d)] / [n/2*(2*a+(3*n-1)*d)]",
            equations=["2*a + (3*n - 1)*d != 0"],
            positive_symbols=["n"],
            proposed_answer="3",
        )
    )
    assert bracket_ok.status == VerificationStatus.VERIFIED

    bracket_conditional = verify_math_claim(
        VerificationRequest(
            check_type="equivalence",
            expression="[3*n/2*(2*a+(3*n-1)*d)] / [n/2*(2*a+(3*n-1)*d)]",
            positive_symbols=["n"],
            proposed_answer="3",
        )
    )
    assert bracket_conditional.status == VerificationStatus.UNVERIFIABLE
    assert bracket_conditional.details["conditional"] is True


def test_q19_python_lists_and_comprehensions_remain_rejected() -> None:
    for bad in ("[1, 2, 3]", "x[0]", "sum([3 + 6*k for k in range(17)])", "[]"):
        res = verify_math_claim(
            VerificationRequest(
                check_type="equivalence",
                expression=bad,
                proposed_answer="3",
            )
        )
        assert res.status == VerificationStatus.UNVERIFIABLE
