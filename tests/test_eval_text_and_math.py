"""Tests for CER, WER, Exact/Normalized Match, and mathematical notation metrics."""

from evals.metrics import (
    compute_cer,
    compute_exact_match,
    compute_normalized_match,
    compute_wer,
    evaluate_math_accuracy,
    normalize_text_preserving_math,
)


def test_normalization_preserves_math_operators() -> None:
    text = "  Solve:   2x - 5  =  \\frac{x^2 + 1}{2}  "
    norm = normalize_text_preserving_math(text)
    assert "-" in norm
    assert "=" in norm
    assert "+" in norm
    assert "^" in norm
    assert "\\frac" in norm


def test_cer_and_wer_exact_and_partial_errors() -> None:
    assert compute_cer("2x + 3 = 7", "2x + 3 = 7") == 0.0
    assert compute_cer("abcd", "abxd") == 0.25
    assert compute_cer("", "") == 0.0
    assert compute_cer("", "x") == 1.0

    assert compute_wer("Find x for 2x = 6", "find x for 2x = 6") == 0.0
    assert compute_wer("a b c d", "a x c d") == 0.25
    assert compute_wer("", "") == 0.0


def test_exact_and_normalized_match() -> None:
    assert compute_exact_match("x + 1 = 2", "x + 1 = 2") is True
    assert compute_exact_match("Solve x+1=2", "solve x+1=2") is False
    assert compute_normalized_match("Solve   x + 1 = 2", "solve x + 1 = 2") is True
    assert compute_normalized_match("x + 1 = 2", "x - 1 = 2") is False


def test_math_accuracy_detects_missing_negative_sign_and_superscript() -> None:
    res = evaluate_math_accuracy(
        expected_text=r"Evaluate \frac{-b + \sqrt{b^2 - 4ac}}{2a}",
        actual_text=r"Evaluate \frac{b + \sqrt{b - 4ac}}{2a}",
        expected_expressions=[r"\frac{-b + \sqrt{b^2 - 4ac}}{2a}"],
        actual_expressions=[r"\frac{b + \sqrt{b - 4ac}}{2a}"],
    )
    assert res.sign_accuracy is not None and res.sign_accuracy < 1.0
    assert res.superscript_preservation == 0.0
    assert res.root_preservation == 0.0
    assert res.unevaluated_expressions == 1
    assert res.expression_results[0].status == "unevaluated"
    assert any(err.startswith("sign:") for err in res.symbol_errors)
    assert any(err.startswith("superscript:") for err in res.symbol_errors)


def test_math_accuracy_safe_ast_expression_match() -> None:
    res = evaluate_math_accuracy(
        expected_text="2*x + 3",
        actual_text="2*x + 3",
        expected_expressions=["x^2 + 1"],
        actual_expressions=["x**2 + 1"],
    )
    assert res.expression_match_rate == 1.0
    assert res.expression_results[0].method == "safe_ast"
    assert res.expression_results[0].status == "matched"
