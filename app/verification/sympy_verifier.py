"""Safe, resource-bounded SymPy deterministic mathematical verifier.

Security note:
This module parses expressions through an explicit Python AST allowlist and
constructs SymPy objects directly. It NEVER calls `eval`, `exec`, or raw
`sympy.sympify` on untrusted strings. While AST validation and resource limits
mitigate expression injection and common DoS patterns, AST validation alone
does NOT provide complete OS/process isolation.
"""

import ast
import math
import re
from typing import Any

import sympy as sp

from app.verification.schemas import (
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
)

# Resource & complexity bounds
MAX_INPUT_LENGTH = 256
MAX_AST_NODES = 64
MAX_AST_DEPTH = 12
MAX_INTEGER_DIGITS = 12
MAX_EXPONENT_MAGNITUDE = 20
MAX_SYMBOLS = 6

_ALLOWED_SYMBOL_NAMES: frozenset[str] = frozenset(
    {chr(c) for c in range(ord("a"), ord("z") + 1)}
    | {chr(c) for c in range(ord("A"), ord("Z") + 1)}
    | {"alpha", "beta", "gamma", "theta"}
)
# Safe indexed mathematical symbol names (e.g., S24, S_24, T10, a_1) — blocks arbitrary identifiers.
_INDEXED_SYMBOL_RE = re.compile(r"^[A-Za-z]_?\d{1,3}$")


def _is_allowed_symbol(name: str) -> bool:
    return name in _ALLOWED_SYMBOL_NAMES or bool(_INDEXED_SYMBOL_RE.match(name))

_ALLOWED_CONSTANTS: dict[str, sp.Expr] = {
    "pi": sp.pi,
    "e": sp.E,
}

_ALLOWED_FUNCTIONS: dict[str, Any] = {
    "sqrt": sp.sqrt,
    "abs": sp.Abs,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "log": sp.log,
    "exp": sp.exp,
}

_ALLOWED_BINOPS: tuple[type[ast.operator], ...] = (
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
)

_UNSUPPORTED_MARKERS = re.compile(r"(\\[a-zA-Z]+|∫|∑|√|±|≤|≥|≠)")


class UnsafeExpressionError(ValueError):
    """Raised when an expression violates the safe AST allowlist or limits."""


def _insert_implicit_multiplication(expr: str) -> str:
    """Safely insert '*' for common mathematical implicit multiplication forms.

    Handles:
    - `6a` -> `6*a`, `23d` -> `23*d`
    - `12(2a+23d)` -> `12*(2*a+23*d)`
    - `(q-1)(-1)` -> `(q-1)*(-1)`
    - `(a+b)c` -> `(a+b)*c`
    - `a(b+c)` -> `a*(b+c)` ONLY when `a` is NOT an allowlisted function name.
    Never modifies attribute access (`.`), indexing (`[...]`), or multi-char
    disallowed call names like `__import__(` or `eval(`.
    """
    out = expr
    # 1. Digit immediately followed by letter or '(' -> insert '*'
    out = re.sub(r"(\d)([A-Za-z(])", r"\1*\2", out)
    # 2. ')' immediately followed by digit, letter, or '(' -> insert '*'
    out = re.sub(r"(\))([0-9A-Za-z(])", r"\1*\2", out)
    # 3. Single ASCII letter followed by '(' ONLY if not preceded by another identifier char
    #    (preserves `sqrt(`, `sin(`, `eval(`, `open(`, `__import__(`, `obj.fn(` intact!)
    def _letter_before_paren(match: re.Match[str]) -> str:
        letter = match.group(1)
        return f"{letter}*("

    out = re.sub(r"(?<![A-Za-z0-9_.])([A-Za-z])\(", _letter_before_paren, out)
    return out


def _preprocess_caret(raw: str) -> str:
    normalized = raw.strip().replace("^", "**").replace("×", "*").replace("−", "-")
    return _insert_implicit_multiplication(normalized)


def _ast_depth(node: ast.AST, current: int = 1) -> int:
    max_d = current
    for child in ast.iter_child_nodes(node):
        child_d = _ast_depth(child, current + 1)
        if child_d > max_d:
            max_d = child_d
    return max_d


def _convert_ast_node(node: ast.AST, symbols: dict[str, sp.Symbol]) -> sp.Expr:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError("Only numeric constants are permitted.")
        if isinstance(node.value, int) and len(str(abs(node.value))) > MAX_INTEGER_DIGITS:
            raise UnsafeExpressionError("Integer constant exceeds maximum allowed digits.")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise UnsafeExpressionError("Non-finite numeric constant is not permitted.")
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        return sp.Rational(str(node.value))

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[node.id]
        if not _is_allowed_symbol(node.id):
            raise UnsafeExpressionError(f"Symbol '{node.id}' is not in the allowed set.")
        if node.id not in symbols:
            if len(symbols) >= MAX_SYMBOLS:
                raise UnsafeExpressionError("Expression exceeds maximum distinct symbols.")
            symbols[node.id] = sp.Symbol(node.id)
        return symbols[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _convert_ast_node(node.operand, symbols)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise UnsafeExpressionError(f"Unsupported unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise UnsafeExpressionError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _convert_ast_node(node.left, symbols)
        right = _convert_ast_node(node.right, symbols)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise UnsafeExpressionError("Division by zero detected.")
            return left / right
        if isinstance(node.op, ast.Pow):
            # Guard against huge exponents (e.g. 9**9**9) that could exhaust CPU/RAM.
            if right.is_number:
                try:
                    exp_val = complex(right.evalf())
                except Exception as exc:
                    raise UnsafeExpressionError("Exponent could not be evaluated safely.") from exc
                if abs(exp_val.imag) > 1e-12 or abs(exp_val.real) > MAX_EXPONENT_MAGNITUDE:
                    raise UnsafeExpressionError(
                        f"Exponent magnitude exceeds limit of {MAX_EXPONENT_MAGNITUDE}."
                    )
            else:
                raise UnsafeExpressionError("Non-numeric exponents are not supported in safe mode.")
            return left**right

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            raise UnsafeExpressionError("Disallowed function call or attribute access.")
        if node.keywords or len(node.args) != 1:
            raise UnsafeExpressionError("Allowlisted functions accept exactly one positional arg.")
        arg = _convert_ast_node(node.args[0], symbols)
        return _ALLOWED_FUNCTIONS[node.func.id](arg)

    raise UnsafeExpressionError(f"Disallowed syntax construct: {type(node).__name__}")


def safe_parse_expression(raw: str) -> tuple[sp.Expr, dict[str, sp.Symbol]]:
    """Parse a mathematical string into a SymPy expression using a strict AST allowlist."""
    if not raw or not raw.strip():
        raise UnsafeExpressionError("Expression is empty.")
    if len(raw) > MAX_INPUT_LENGTH:
        raise UnsafeExpressionError(f"Expression exceeds max length of {MAX_INPUT_LENGTH} chars.")
    if _UNSUPPORTED_MARKERS.search(raw):
        raise UnsafeExpressionError("Unsupported LaTeX or symbolic notation.")

    normalized = _preprocess_caret(raw)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError("Expression syntax could not be parsed.") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise UnsafeExpressionError(f"Expression exceeds max AST node count of {MAX_AST_NODES}.")
    if _ast_depth(tree) > MAX_AST_DEPTH:
        raise UnsafeExpressionError(f"Expression exceeds max nesting depth of {MAX_AST_DEPTH}.")

    symbols: dict[str, sp.Symbol] = {}
    expr = _convert_ast_node(tree.body, symbols)
    return expr, symbols


def _expressions_equal(left: sp.Expr, right: sp.Expr, tolerance: float) -> tuple[bool | None, str]:
    try:
        diff = sp.simplify(left - right)
        if diff == 0:
            return True, "symbolic_zero"
        if not diff.free_symbols:
            numeric = complex(diff.evalf())
            if abs(numeric.imag) <= tolerance and abs(numeric.real) <= tolerance:
                return True, "numeric_tolerance"
            return False, f"numeric_diff={numeric.real}"
        return False, f"residual={diff}"
    except Exception as exc:
        return None, f"evaluation_error={type(exc).__name__}"


def _verify_multi_equation(request: VerificationRequest) -> VerificationResult:
    """Verify multiple independent equations with optional substitutions or target check."""
    req_id = request.request_id
    raw_equations = list(request.equations)
    if not raw_equations and request.equation:
        raw_equations = [part.strip() for part in request.equation.split(";") if part.strip()]

    if not raw_equations:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason="No equations provided for multi_equation verification.",
            proposed_answer=request.proposed_answer,
        )

    parsed_eqs: list[sp.Eq] = []
    all_symbols: dict[str, sp.Symbol] = {}
    try:
        for eq_str in raw_equations:
            parts = eq_str.split("=")
            if len(parts) != 2:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_MULTI_EQUATION,
                    reason=f"Each equation must contain exactly one '=' sign: '{eq_str}'.",
                    expression="; ".join(raw_equations),
                    proposed_answer=request.proposed_answer,
                )
            lhs, lhs_syms = safe_parse_expression(parts[0])
            rhs, rhs_syms = safe_parse_expression(parts[1])
            all_symbols.update(lhs_syms)
            all_symbols.update(rhs_syms)
            parsed_eqs.append(sp.Eq(lhs, rhs))

        if len(all_symbols) > MAX_SYMBOLS:
            raise UnsafeExpressionError("Combined equations exceed maximum distinct symbols.")

        subs_map: dict[sp.Symbol, sp.Expr] = {}
        expr_claims: list[tuple[str, sp.Expr, str, sp.Expr]] = []
        for var_name, raw_val in request.substitutions.items():
            val_expr, _ = safe_parse_expression(raw_val)
            if _is_allowed_symbol(var_name):
                subs_map[sp.Symbol(var_name)] = val_expr
            else:
                # Never treat compound expressions as variable names; validate safely
                # and verify them as derived claims against the original constraints.
                key_expr, _ = safe_parse_expression(var_name)
                if not key_expr.free_symbols:
                    raise UnsafeExpressionError(
                        f"Substitution key '{var_name}' is not a valid symbol or expression."
                    )
                expr_claims.append((var_name, key_expr, raw_val, val_expr))
    except UnsafeExpressionError as exc:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason=str(exc),
            expression="; ".join(raw_equations),
            proposed_answer=request.proposed_answer,
        )

    # Case 1a: Derived expression claims (e.g., {"2*a + 23*d": "75", "S24": "900"}).
    # Never trust these as substitutions to satisfy the original constraints; solve the
    # original equations independently and check every claim and optional target_expression.
    if expr_claims:
        target_expr: sp.Expr | None = None
        proposed_expr: sp.Expr | None = None
        prop_syms: set[str] = set()
        target_syms: set[str] = set()
        if request.target_expression:
            try:
                target_expr, target_syms = safe_parse_expression(request.target_expression)
                proposed_expr, prop_syms = safe_parse_expression(request.proposed_answer)
            except UnsafeExpressionError as exc:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_MULTI_EQUATION,
                    reason=str(exc),
                    expression="; ".join(raw_equations),
                    proposed_answer=request.proposed_answer,
                )

        preferred = [
            sym
            for name, sym in all_symbols.items()
            if name not in prop_syms and name in target_syms
        ]
        others = [
            sym
            for name, sym in all_symbols.items()
            if name not in prop_syms and name not in target_syms
        ]
        solve_vars = preferred + others or list(all_symbols.values())
        try:
            solutions = sp.solve(parsed_eqs, solve_vars, dict=True)
        except Exception as exc:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=f"Could not solve equation system safely ({type(exc).__name__}).",
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )
        if not solutions:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason="No symbolic solution found to verify derived expressions.",
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )

        sol = solutions[0]
        checks = []
        all_ok = True
        has_unverifiable = False

        claim_items: list[tuple[str, str, sp.Expr, str, sp.Expr]] = [
            ("derived_expression", raw_k, k_expr, raw_v, v_expr)
            for raw_k, k_expr, raw_v, v_expr in expr_claims
        ]
        for sym, v_expr in subs_map.items():
            claim_items.append(
                ("derived_symbol", sym.name, sym, str(v_expr), v_expr)
            )

        for check_kind, raw_k, k_expr, raw_v, v_expr in claim_items:
            evaluated = sp.simplify(k_expr.subs(sol))
            extra_syms = evaluated.free_symbols - v_expr.free_symbols
            if extra_syms:
                has_unverifiable = True
                checks.append(
                    {
                        "check": check_kind,
                        "expression": raw_k,
                        "evaluated": str(evaluated),
                        "claimed": raw_v,
                        "satisfied": None,
                        "comparison": "unresolved_free_symbols",
                    }
                )
                continue
            ok, detail = _expressions_equal(evaluated, v_expr, request.tolerance)
            if ok is None:
                has_unverifiable = True
                checks.append(
                    {
                        "check": check_kind,
                        "expression": raw_k,
                        "evaluated": str(evaluated),
                        "claimed": raw_v,
                        "satisfied": None,
                        "comparison": detail,
                    }
                )
                continue
            checks.append(
                {
                    "check": check_kind,
                    "expression": raw_k,
                    "evaluated": str(evaluated),
                    "claimed": raw_v,
                    "satisfied": ok,
                    "comparison": detail,
                }
            )
            if not ok:
                all_ok = False

        if target_expr is not None and proposed_expr is not None:
            evaluated_target = sp.simplify(target_expr.subs(sol))
            target_ok, target_detail = _expressions_equal(
                evaluated_target, proposed_expr, request.tolerance
            )
            if target_ok is None:
                has_unverifiable = True
                checks.append(
                    {
                        "check": "target_expression",
                        "target": request.target_expression,
                        "evaluated": str(evaluated_target),
                        "proposed": request.proposed_answer,
                        "satisfied": None,
                        "comparison": target_detail,
                    }
                )
            else:
                checks.append(
                    {
                        "check": "target_expression",
                        "target": request.target_expression,
                        "evaluated": str(evaluated_target),
                        "proposed": request.proposed_answer,
                        "satisfied": target_ok,
                        "comparison": target_detail,
                    }
                )
                if not target_ok:
                    all_ok = False

        if not all_ok:
            status = VerificationStatus.INCORRECT
            reason = "One or more derived expressions or target checks FAILED against original constraints."
        elif has_unverifiable:
            status = VerificationStatus.UNVERIFIABLE
            reason = "Could not fully verify all derived expressions from original constraints."
        else:
            status = VerificationStatus.VERIFIED
            reason = "All derived expressions and target checks are verified against original constraints."

        return VerificationResult(
            request_id=req_id,
            status=status,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason=reason,
            expression="; ".join(raw_equations),
            proposed_answer=request.proposed_answer,
            details={"checks": checks},
        )

    # Case 1b: Explicit variable substitutions -> check EVERY equation AND optional target_expression.
    if subs_map:
        checks: list[dict[str, Any]] = []
        all_ok = True
        for eq_str, eq_obj in zip(raw_equations, parsed_eqs, strict=True):
            equal, detail = _expressions_equal(
                eq_obj.lhs.subs(subs_map), eq_obj.rhs.subs(subs_map), request.tolerance
            )
            if equal is None:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_MULTI_EQUATION,
                    reason=f"Could not evaluate constraint '{eq_str}'.",
                    expression="; ".join(raw_equations),
                    proposed_answer=request.proposed_answer,
                    details={"detail": detail},
                )
            checks.append({"equation": eq_str, "satisfied": equal, "comparison": detail})
            if not equal:
                all_ok = False

        if request.target_expression:
            try:
                target_expr, _ = safe_parse_expression(request.target_expression)
                proposed_expr, _ = safe_parse_expression(request.proposed_answer)
            except UnsafeExpressionError as exc:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_MULTI_EQUATION,
                    reason=str(exc),
                    expression="; ".join(raw_equations),
                    proposed_answer=request.proposed_answer,
                    details={"checks": checks},
                )
            evaluated_target = sp.simplify(target_expr.subs(subs_map))
            target_ok, target_detail = _expressions_equal(
                evaluated_target, proposed_expr, request.tolerance
            )
            if target_ok is None:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_MULTI_EQUATION,
                    reason="Could not compare target expression with proposed answer.",
                    expression="; ".join(raw_equations),
                    proposed_answer=request.proposed_answer,
                    details={"checks": checks, "detail": target_detail},
                )
            checks.append(
                {
                    "check": "target_expression",
                    "target": request.target_expression,
                    "evaluated": str(evaluated_target),
                    "proposed": request.proposed_answer,
                    "satisfied": target_ok,
                    "comparison": target_detail,
                }
            )
            if not target_ok:
                all_ok = False

        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if all_ok else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason=(
                "All equations and target answer checks passed."
                if all_ok
                else "One or more equations or target answer checks FAILED."
            ),
            expression="; ".join(raw_equations),
            proposed_answer=request.proposed_answer,
            details={"checks": checks},
        )

    # Case 2: Target expression under equation constraints (e.g., Q11 & Q13).
    if request.target_expression:
        try:
            target_expr, target_syms = safe_parse_expression(request.target_expression)
            proposed_expr, prop_syms = safe_parse_expression(request.proposed_answer)
        except UnsafeExpressionError as exc:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=str(exc),
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )

        # Solve for target symbols first, then remaining equation symbols not in proposed_answer.
        preferred = [
            sym
            for name, sym in all_symbols.items()
            if name not in prop_syms and name in target_syms
        ]
        others = [
            sym
            for name, sym in all_symbols.items()
            if name not in prop_syms and name not in target_syms
        ]
        solve_vars = preferred + others
        if not solve_vars:
            solve_vars = list(all_symbols.values())
        try:
            solutions = sp.solve(parsed_eqs, solve_vars, dict=True)
        except Exception as exc:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=f"Could not solve equation system safely ({type(exc).__name__}).",
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )
        if not solutions:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason="No symbolic solution found to verify target expression.",
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )
        sol = solutions[0]
        evaluated_target = sp.simplify(target_expr.subs(sol))
        equal, detail = _expressions_equal(evaluated_target, proposed_expr, request.tolerance)
        if equal is None:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason="Could not compare constrained target expression with proposed answer.",
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if equal else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason=(
                "Target expression satisfies all supplied equation constraints."
                if equal
                else "Target expression does NOT match proposed answer under constraints."
            ),
            expression="; ".join(raw_equations),
            proposed_answer=request.proposed_answer,
            details={"target": request.target_expression, "evaluated": str(evaluated_target), "comparison": detail},
        )

    # Case 3: Ground-truth numeric/constant identities (e.g. "2*8*14=224; 14=7*2; 8-2=14-8").
    checks = []
    all_ok = True
    for eq_str, eq_obj in zip(raw_equations, parsed_eqs, strict=True):
        if eq_obj.free_symbols:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=(
                    "Multi-equation check has free variables; provide 'substitutions' "
                    "or 'target_expression'."
                ),
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )
        equal, detail = _expressions_equal(eq_obj.lhs, eq_obj.rhs, request.tolerance)
        if equal is None:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=f"Could not evaluate identity '{eq_str}'.",
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
            )
        checks.append({"equation": eq_str, "satisfied": equal, "comparison": detail})
        if not equal:
            all_ok = False
    return VerificationResult(
        request_id=req_id,
        status=VerificationStatus.VERIFIED if all_ok else VerificationStatus.INCORRECT,
        method=VerificationMethod.SYMPY_MULTI_EQUATION,
        reason=(
            "All independent equations/identities hold deterministically."
            if all_ok
            else "One or more independent equations/identities failed."
        ),
        expression="; ".join(raw_equations),
        proposed_answer=request.proposed_answer,
        details={"checks": checks},
    )


def verify_math_claim(request: VerificationRequest) -> VerificationResult:
    """Independently verify a supported mathematical claim using SymPy."""
    req_id = request.request_id

    if request.check_type == "multi_equation":
        return _verify_multi_equation(request)

    if request.check_type == "equivalence":
        if not request.expression:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_EQUIVALENCE,
                reason="Missing 'expression' for equivalence check.",
                proposed_answer=request.proposed_answer,
            )
        try:
            ref_expr, _ = safe_parse_expression(request.expression)
            prop_expr, _ = safe_parse_expression(request.proposed_answer)
        except UnsafeExpressionError as exc:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_EQUIVALENCE,
                reason=str(exc),
                expression=request.expression,
                proposed_answer=request.proposed_answer,
            )

        equal, detail = _expressions_equal(ref_expr, prop_expr, request.tolerance)
        if equal is None:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_EQUIVALENCE,
                reason="Could not simplify or compare expressions safely.",
                expression=request.expression,
                proposed_answer=request.proposed_answer,
                details={"detail": detail},
            )
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if equal else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_EQUIVALENCE,
            reason=(
                "Expressions are mathematically equivalent."
                if equal
                else "Expressions are not mathematically equivalent."
            ),
            expression=request.expression,
            proposed_answer=request.proposed_answer,
            details={"comparison": detail},
        )

    if request.check_type == "substitution":
        if not request.equation or not request.variable:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason="Both 'equation' and 'variable' are required for substitution check.",
                proposed_answer=request.proposed_answer,
            )
        parts = request.equation.split("=")
        if len(parts) != 2:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason="Equation must contain exactly one '=' sign.",
                expression=request.equation,
                proposed_answer=request.proposed_answer,
            )
        if not _is_allowed_symbol(request.variable):
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason=f"Variable '{request.variable}' is not in the allowed symbol set.",
                expression=request.equation,
                proposed_answer=request.proposed_answer,
            )
        try:
            lhs, _ = safe_parse_expression(parts[0])
            rhs, _ = safe_parse_expression(parts[1])
            val, _ = safe_parse_expression(request.proposed_answer)
            var_sym = sp.Symbol(request.variable)
            lhs_sub = lhs.subs(var_sym, val)
            rhs_sub = rhs.subs(var_sym, val)
        except UnsafeExpressionError as exc:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason=str(exc),
                expression=request.equation,
                proposed_answer=request.proposed_answer,
            )

        equal, detail = _expressions_equal(lhs_sub, rhs_sub, request.tolerance)
        if equal is None:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason="Could not evaluate equation after substitution.",
                expression=request.equation,
                proposed_answer=request.proposed_answer,
                details={"detail": detail},
            )
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if equal else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_SUBSTITUTION,
            reason=(
                f"Substituting {request.variable} = {request.proposed_answer} satisfies the equation."
                if equal
                else f"Substituting {request.variable} = {request.proposed_answer} does not satisfy the equation."
            ),
            expression=request.equation,
            proposed_answer=request.proposed_answer,
            details={"comparison": detail, "variable": request.variable},
        )

    # Numeric constant comparison
    if not request.expression:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_NUMERIC,
            reason="Missing 'expression' for numeric comparison.",
            proposed_answer=request.proposed_answer,
        )
    try:
        ref_expr, _ = safe_parse_expression(request.expression)
        prop_expr, _ = safe_parse_expression(request.proposed_answer)
    except UnsafeExpressionError as exc:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_NUMERIC,
            reason=str(exc),
            expression=request.expression,
            proposed_answer=request.proposed_answer,
        )

    if ref_expr.free_symbols or prop_expr.free_symbols:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_NUMERIC,
            reason="Numeric comparison requires constant expressions without free variables.",
            expression=request.expression,
            proposed_answer=request.proposed_answer,
        )

    try:
        ref_val = complex(ref_expr.evalf())
        prop_val = complex(prop_expr.evalf())
        equal = (
            math.isclose(ref_val.real, prop_val.real, rel_tol=request.tolerance, abs_tol=request.tolerance)
            and math.isclose(ref_val.imag, prop_val.imag, rel_tol=request.tolerance, abs_tol=request.tolerance)
        )
    except Exception as exc:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_NUMERIC,
            reason=f"Numeric evaluation failed ({type(exc).__name__}).",
            expression=request.expression,
            proposed_answer=request.proposed_answer,
        )

    return VerificationResult(
        request_id=req_id,
        status=VerificationStatus.VERIFIED if equal else VerificationStatus.INCORRECT,
        method=VerificationMethod.SYMPY_NUMERIC,
        reason=(
            "Numeric values match within tolerance."
            if equal
            else "Numeric values do not match within tolerance."
        ),
        expression=request.expression,
        proposed_answer=request.proposed_answer,
        details={"expected": ref_val.real, "proposed": prop_val.real, "tolerance": request.tolerance},
    )
