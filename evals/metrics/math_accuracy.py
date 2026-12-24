"""Deterministic mathematical notation accuracy metrics.

Uses explicit symbol extraction and safe AST-based numeric/algebraic checking
for supported expressions. Unsupported symbolic forms (e.g., LaTeX integrals,
matrices, or arbitrary notation) are reported explicitly as `unevaluated`
rather than silently altered or guessed.
"""

import ast
from collections import Counter
import re
from typing import Literal

from pydantic import BaseModel, Field

_OPERATOR_RE = re.compile(r"(?:\\pm|\\times|\\div|\\leq|\\geq|\\neq|!=|<=|>=|->|[+=*/<>±×÷≤≥≠])")
_SIGN_RE = re.compile(r"(?<![A-Za-z0-9_])-|−")
_SUPERSCRIPT_RE = re.compile(r"\^(?:\{[^}]+\}|[A-Za-z0-9+\-]+)|[²³⁴⁵⁶⁷⁸⁹⁰]")
_SUBSCRIPT_RE = re.compile(r"_(?:\{[^}]+\}|[A-Za-z0-9+\-]+)|[₀₁₂₃₄₅₆₇₈₉]")
_FRACTION_RE = re.compile(r"\\frac\s*\{[^}]*\}\s*\{[^}]*\}|\b[A-Za-z0-9)]+\s*/\s*[A-Za-z0-9(]+")
_ROOT_RE = re.compile(r"\\sqrt(?:\[[^\]]*\])?\s*\{[^}]*\}|√[A-Za-z0-9({]+|√")
_BRACKET_RE = re.compile(r"[()\[\]{}]")

_SAFE_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _multiset_accuracy(expected: list[str], actual: list[str]) -> float | None:
    """Return F1-style multiset preservation score in [0.0, 1.0], or None if not applicable."""
    if not expected and not actual:
        return None
    if not expected:
        return 0.0
    exp_counts = Counter(expected)
    act_counts = Counter(actual)
    matched = sum((exp_counts & act_counts).values())
    total = max(len(expected), len(actual))
    return round(matched / total, 6)


def _symbol_errors(category: str, expected: list[str], actual: list[str]) -> list[str]:
    exp_counts = Counter(expected)
    act_counts = Counter(actual)
    errors: list[str] = []
    for sym, count in (exp_counts - act_counts).items():
        errors.append(f"{category}: missing '{sym}' x{count}")
    for sym, count in (act_counts - exp_counts).items():
        errors.append(f"{category}: unexpected '{sym}' x{count}")
    return errors


def _safe_ast_signature(expr: str) -> str | None:
    """Parse simple arithmetic/algebraic expression safely via Python AST.

    Returns canonical AST dump string if supported, or None if unsupported.
    """
    candidate = expr.strip()
    if not candidate or any(tok in candidate for tok in ("\\", "∫", "∑", "√", "→", "->")):
        return None
    candidate = candidate.replace("^", "**")
    try:
        tree = ast.parse(candidate, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_AST_NODES):
            return None
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float)):
            return None
    return ast.dump(tree, include_attributes=False)


class ExpressionMatchResult(BaseModel):
    """Per-expression safe matching status."""

    expected: str
    actual: str | None = None
    status: Literal["matched", "mismatch", "unevaluated"]
    method: Literal["exact", "safe_ast", "none"] = "none"


class MathAccuracyResult(BaseModel):
    """Detailed symbol-level and expression-level mathematical notation accuracy."""

    operator_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    sign_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    superscript_preservation: float | None = Field(default=None, ge=0.0, le=1.0)
    subscript_preservation: float | None = Field(default=None, ge=0.0, le=1.0)
    fraction_preservation: float | None = Field(default=None, ge=0.0, le=1.0)
    root_preservation: float | None = Field(default=None, ge=0.0, le=1.0)
    bracket_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    expression_match_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    unevaluated_expressions: int = Field(default=0, ge=0)
    expression_results: list[ExpressionMatchResult] = Field(default_factory=list)
    symbol_errors: list[str] = Field(default_factory=list)


def evaluate_math_accuracy(
    *,
    expected_text: str,
    actual_text: str,
    expected_expressions: list[str] | None = None,
    actual_expressions: list[str] | None = None,
) -> MathAccuracyResult:
    """Evaluate mathematical symbol preservation and safe expression matching."""
    exp_ops = _OPERATOR_RE.findall(expected_text)
    act_ops = _OPERATOR_RE.findall(actual_text)
    exp_signs = _SIGN_RE.findall(expected_text)
    act_signs = _SIGN_RE.findall(actual_text)
    exp_sup = _SUPERSCRIPT_RE.findall(expected_text)
    act_sup = _SUPERSCRIPT_RE.findall(actual_text)
    exp_sub = _SUBSCRIPT_RE.findall(expected_text)
    act_sub = _SUBSCRIPT_RE.findall(actual_text)
    exp_frac = _FRACTION_RE.findall(expected_text)
    act_frac = _FRACTION_RE.findall(actual_text)
    exp_root = _ROOT_RE.findall(expected_text)
    act_root = _ROOT_RE.findall(actual_text)
    exp_brk = _BRACKET_RE.findall(expected_text)
    act_brk = _BRACKET_RE.findall(actual_text)

    symbol_errors: list[str] = []
    for label, exp_items, act_items in (
        ("operator", exp_ops, act_ops),
        ("sign", exp_signs, act_signs),
        ("superscript", exp_sup, act_sup),
        ("subscript", exp_sub, act_sub),
        ("fraction", exp_frac, act_frac),
        ("root", exp_root, act_root),
        ("bracket", exp_brk, act_brk),
    ):
        symbol_errors.extend(_symbol_errors(label, exp_items, act_items))

    exp_list = expected_expressions or []
    act_list = actual_expressions or []
    expr_results: list[ExpressionMatchResult] = []
    unevaluated = 0
    matched = 0
    evaluated = 0

    for idx, exp_expr in enumerate(exp_list):
        act_expr = act_list[idx] if idx < len(act_list) else None
        if act_expr is None:
            expr_results.append(
                ExpressionMatchResult(expected=exp_expr, actual=None, status="mismatch")
            )
            evaluated += 1
            continue

        if exp_expr.strip() == act_expr.strip():
            expr_results.append(
                ExpressionMatchResult(
                    expected=exp_expr, actual=act_expr, status="matched", method="exact"
                )
            )
            matched += 1
            evaluated += 1
            continue

        exp_sig = _safe_ast_signature(exp_expr)
        act_sig = _safe_ast_signature(act_expr)
        if exp_sig is not None and act_sig is not None:
            is_match = exp_sig == act_sig
            expr_results.append(
                ExpressionMatchResult(
                    expected=exp_expr,
                    actual=act_expr,
                    status="matched" if is_match else "mismatch",
                    method="safe_ast",
                )
            )
            evaluated += 1
            if is_match:
                matched += 1
        else:
            expr_results.append(
                ExpressionMatchResult(
                    expected=exp_expr, actual=act_expr, status="unevaluated", method="none"
                )
            )
            unevaluated += 1

    match_rate = round(matched / evaluated, 6) if evaluated > 0 else None

    return MathAccuracyResult(
        operator_accuracy=_multiset_accuracy(exp_ops, act_ops),
        sign_accuracy=_multiset_accuracy(exp_signs, act_signs),
        superscript_preservation=_multiset_accuracy(exp_sup, act_sup),
        subscript_preservation=_multiset_accuracy(exp_sub, act_sub),
        fraction_preservation=_multiset_accuracy(exp_frac, act_frac),
        root_preservation=_multiset_accuracy(exp_root, act_root),
        bracket_accuracy=_multiset_accuracy(exp_brk, act_brk),
        expression_match_rate=match_rate,
        unevaluated_expressions=unevaluated,
        expression_results=expr_results,
        symbol_errors=symbol_errors,
    )
