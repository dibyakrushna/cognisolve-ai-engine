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


_COMPREHENSION_RE = re.compile(r"\b(for|in|if|lambda|def|import)\b")


def _normalize_grouping_brackets(raw: str) -> str:
    """Convert mathematical grouping brackets `[...]` to `(...)` without allowing Python lists.

    Rejects normalization (leaving `[...]` untouched for AST rejection) when:
    - `[` follows an identifier/number/`)`/`]` (subscript indexing like `x[0]`),
    - brackets are empty or contain `,` (Python list literal like `[1, 2]`),
    - brackets contain comprehension/keyword tokens (`for`, `in`, `if`, etc.).
    """
    if "[" not in raw and "]" not in raw:
        return raw

    chars = list(raw)
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for idx, ch in enumerate(chars):
        if ch == "[":
            stack.append(idx)
        elif ch == "]":
            if not stack:
                return raw
            start = stack.pop()
            pairs.append((start, idx))
    if stack:
        return raw

    # Validate innermost-to-outermost so nested grouping brackets like `[a + [b]]` work safely.
    for start, end in pairs:
        if start > 0 and (chars[start - 1].isalnum() or chars[start - 1] in "_)]"):
            continue
        inner = "".join(chars[start + 1 : end]).strip()
        if not inner or "," in inner or _COMPREHENSION_RE.search(inner):
            continue
        chars[start] = "("
        chars[end] = ")"
    return "".join(chars)


def _preprocess_caret(raw: str) -> str:
    normalized = raw.strip().replace("^", "**").replace("×", "*").replace("−", "-")
    normalized = _normalize_grouping_brackets(normalized)
    return _insert_implicit_multiplication(normalized)


def _ast_depth(node: ast.AST, current: int = 1) -> int:
    max_d = current
    for child in ast.iter_child_nodes(node):
        child_d = _ast_depth(child, current + 1)
        if child_d > max_d:
            max_d = child_d
    return max_d


def _validate_exact_log_domain(arg: sp.Expr, base: sp.Expr | None = None) -> None:
    """Enforce exact real-domain positivity checks for log arguments and bases."""
    if base is not None:
        if not base.is_number:
            raise UnsafeExpressionError(
                "Logarithm base must be a provably positive real number not equal to 1."
            )
        if base.is_real is not True or base.is_positive is not True:
            raise UnsafeExpressionError(
                "Logarithm base must be a provably positive real number not equal to 1."
            )
        base_minus_one = sp.simplify(base - 1)
        if base_minus_one.is_zero is not False:
            raise UnsafeExpressionError(
                "Logarithm base must be a provably positive real number not equal to 1."
            )

    if arg.is_number:
        if arg.is_real is not True or arg.is_positive is not True:
            raise UnsafeExpressionError(
                "Logarithm argument must be a provably positive real number."
            )


def _validate_substituted_log_domains(expr: sp.Expr) -> None:
    """Reject nonpositive or non-real log arguments introduced after substitution."""
    for log_node in expr.atoms(sp.log):
        if len(log_node.args) != 1:
            raise UnsafeExpressionError("Unsupported logarithm form after substitution.")
        _validate_exact_log_domain(log_node.args[0])


def _convert_ast_node(
    node: ast.AST,
    symbols: dict[str, sp.Symbol],
    subs_map: dict[sp.Symbol, sp.Expr] | None = None,
) -> sp.Expr:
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
        operand = _convert_ast_node(node.operand, symbols, subs_map)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise UnsafeExpressionError(f"Unsupported unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise UnsafeExpressionError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _convert_ast_node(node.left, symbols, subs_map)
        right = _convert_ast_node(node.right, symbols, subs_map)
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
            exp_expr = (
                right.subs(subs_map) if (not right.is_number and subs_map is not None) else right
            )
            if exp_expr.is_number:
                try:
                    exp_val = complex(exp_expr.evalf())
                except Exception as exc:
                    raise UnsafeExpressionError("Exponent could not be evaluated safely.") from exc
                if abs(exp_val.imag) > 1e-12 or abs(exp_val.real) > MAX_EXPONENT_MAGNITUDE:
                    raise UnsafeExpressionError(
                        f"Exponent magnitude exceeds limit of {MAX_EXPONENT_MAGNITUDE}."
                    )
                base_check = (
                    left.subs(subs_map) if (not left.is_number and subs_map is not None) else left
                )
                if base_check.is_number and base_check == 0 and exp_val.real <= 0:
                    raise UnsafeExpressionError("Zero base with nonpositive exponent is undefined.")
                if not right.is_number and subs_map is not None:
                    return base_check**exp_expr
            else:
                raise UnsafeExpressionError("Non-numeric exponents are not supported in safe mode.")
            return left**right

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            raise UnsafeExpressionError("Disallowed function call or attribute access.")
        if node.keywords:
            raise UnsafeExpressionError("Keyword arguments are not permitted.")
        if node.func.id == "log" and len(node.args) == 2:
            arg = _convert_ast_node(node.args[0], symbols, subs_map)
            base = _convert_ast_node(node.args[1], symbols, subs_map)
            arg_check = arg.subs(subs_map) if (not arg.is_number and subs_map is not None) else arg
            _validate_exact_log_domain(arg_check, base)
            return sp.log(arg) / sp.log(base)
        if len(node.args) != 1:
            raise UnsafeExpressionError("Allowlisted functions accept exactly one positional arg.")
        arg = _convert_ast_node(node.args[0], symbols, subs_map)
        if node.func.id == "log":
            arg_check = arg.subs(subs_map) if (not arg.is_number and subs_map is not None) else arg
            _validate_exact_log_domain(arg_check)
        return _ALLOWED_FUNCTIONS[node.func.id](arg)

    raise UnsafeExpressionError(f"Disallowed syntax construct: {type(node).__name__}")


def _safe_parse_expression_impl(
    raw: str,
    subs_map: dict[sp.Symbol, sp.Expr] | None = None,
) -> tuple[sp.Expr, dict[str, sp.Symbol]]:
    """Internal AST-allowlisted parser with optional substitution-aware exponent checks."""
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
    expr = _convert_ast_node(tree.body, symbols, subs_map)
    return expr, symbols


def safe_parse_expression(raw: str) -> tuple[sp.Expr, dict[str, sp.Symbol]]:
    """Parse a mathematical string into a SymPy expression using a strict AST allowlist."""
    return _safe_parse_expression_impl(raw, subs_map=None)


def _safe_parse_expression_for_substitution(
    raw: str,
    subs_map: dict[sp.Symbol, sp.Expr],
) -> tuple[sp.Expr, dict[str, sp.Symbol]]:
    """Parse an equation side strictly for check_type='substitution' with bounded exponents."""
    return _safe_parse_expression_impl(raw, subs_map=subs_map)


def _collect_ast_divisors(raw: str) -> list[sp.Expr]:
    """Extract all division RHS expressions from the unsimplified AST (before SymPy cancellation)."""
    normalized = _preprocess_caret(raw)
    tree = ast.parse(normalized, mode="eval")
    divisors: list[sp.Expr] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            symbols: dict[str, sp.Symbol] = {}
            divisors.append(_convert_ast_node(node.right, symbols))
    return divisors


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


_PROGRESSION_LABELS: dict[str, str] = {
    "ap": "ap",
    "a.p": "ap",
    "a.p.": "ap",
    "arithmetic progression": "ap",
    "arithmetic": "ap",
    "gp": "gp",
    "g.p": "gp",
    "g.p.": "gp",
    "geometric progression": "gp",
    "geometric": "gp",
    "agp": "agp",
    "a.g.p": "agp",
    "a.g.p.": "agp",
    "arithmetico-geometric progression": "agp",
    "hp": "hp",
    "h.p": "hp",
    "h.p.": "hp",
    "harmonic progression": "hp",
    "harmonic": "hp",
    "none": "none",
    "none of these": "none",
    "none of the above": "none",
    "neither": "none",
}


def _normalize_progression_label(text: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", text.strip().lower()).rstrip(".")
    if cleaned in _PROGRESSION_LABELS:
        return _PROGRESSION_LABELS[cleaned]
    if f"{cleaned}." in _PROGRESSION_LABELS:
        return _PROGRESSION_LABELS[f"{cleaned}."]
    return None


def _is_classification_answer(text: str) -> bool:
    return _normalize_progression_label(text) is not None


def _is_strictly_positive_expr(expr: sp.Expr, positive_syms: set[str]) -> bool:
    """Conservatively return True only when expr is provably strictly positive."""
    if expr.is_number:
        try:
            val = complex(expr.evalf())
            return abs(val.imag) <= 1e-12 and val.real > 0
        except Exception:
            return False
    if isinstance(expr, sp.Symbol):
        return expr.name in positive_syms
    if isinstance(expr, sp.Mul):
        return all(_is_strictly_positive_expr(arg, positive_syms) for arg in expr.args)
    if isinstance(expr, sp.Add):
        return all(_is_strictly_positive_expr(arg, positive_syms) for arg in expr.args)
    if isinstance(expr, sp.Pow):
        base, exp = expr.args
        return _is_strictly_positive_expr(base, positive_syms) and exp.is_real
    return False


def _extract_nonzero_expressions(equations: list[str]) -> list[sp.Expr]:
    """Parse explicit nonzero constraints of the form `<expr> != 0` safely."""
    nonzero: list[sp.Expr] = []
    for eq in equations:
        if "!=" not in eq:
            continue
        parts = eq.split("!=")
        if len(parts) != 2:
            continue
        lhs_str, rhs_str = parts[0].strip(), parts[1].strip()
        try:
            lhs_expr, _ = safe_parse_expression(lhs_str)
            rhs_expr, _ = safe_parse_expression(rhs_str)
        except UnsafeExpressionError:
            continue
        diff = sp.simplify(lhs_expr - rhs_expr)
        if diff != 0:
            nonzero.append(diff)
    return nonzero


MAX_POLY_DEGREE = 6
MAX_POLY_TERMS = 10


def _is_nonzero_univariate_poly(expr: sp.Expr) -> bool | None:
    """Return True iff expr is an exact univariate QQ polynomial with no real roots."""
    if len(expr.free_symbols) != 1:
        return None
    var = next(iter(expr.free_symbols))
    try:
        poly = sp.Poly(expr, var, domain=sp.QQ)
        deg = poly.degree()
        if deg < 1 or deg > MAX_POLY_DEGREE:
            return None
        terms = poly.terms()
        if len(terms) > MAX_POLY_TERMS:
            return None
        for _, coeff in terms:
            if not isinstance(coeff, sp.Rational):
                return None
            if len(str(abs(coeff.p))) > MAX_INTEGER_DIGITS or len(str(abs(coeff.q))) > MAX_INTEGER_DIGITS:
                return None
        roots = sp.real_roots(poly)
        if len(roots) == 0:
            return True
    except Exception:
        return None
    return None


def _is_nonzero_expr(
    expr: sp.Expr,
    positive_syms: set[str],
    nonzero_exprs: list[sp.Expr] | None = None,
    *,
    allow_real_poly_nonzero: bool = False,
) -> bool | None:
    """Return True if provably nonzero, False if zero, None if conditional/unknown."""
    simplified = sp.simplify(expr)
    if simplified == 0:
        return False
    if not simplified.free_symbols:
        return True
    if _is_strictly_positive_expr(simplified, positive_syms):
        return True
    if _is_strictly_positive_expr(-simplified, positive_syms):
        return True
    if nonzero_exprs:
        for nz in nonzero_exprs:
            if sp.simplify(simplified - nz) == 0 or sp.simplify(simplified + nz) == 0:
                return True
        if isinstance(simplified, sp.Mul):
            factor_checks = [
                _is_nonzero_expr(
                    arg,
                    positive_syms,
                    nonzero_exprs,
                    allow_real_poly_nonzero=allow_real_poly_nonzero,
                )
                for arg in simplified.args
            ]
            if any(check is False for check in factor_checks):
                return False
            if all(check is True for check in factor_checks):
                return True
    if allow_real_poly_nonzero and _is_nonzero_univariate_poly(simplified) is True:
        return True
    return None


def _check_denominators(
    exprs: list[sp.Expr],
    positive_syms: set[str],
    subs: dict[sp.Symbol, sp.Expr] | None = None,
) -> tuple[bool | None, str, list[str]]:
    """Inspect rational denominators before cancellation.

    Returns (status, reason_code, denominators) where:
    - True: all denominators are provably nonzero.
    - False: at least one denominator evaluates to zero.
    - None: at least one symbolic denominator is only conditionally nonzero.
    """
    conditional: list[str] = []
    for expr in exprs:
        try:
            _, denom = sp.fraction(sp.together(expr))
        except Exception:
            return None, "denominator_check_failed", []
        if denom == 1:
            continue
        checked_denom = sp.simplify(denom.subs(subs)) if subs else sp.simplify(denom)
        nz = _is_nonzero_expr(checked_denom, positive_syms)
        if nz is False:
            return False, "zero_denominator", [str(checked_denom)]
        if nz is None:
            conditional.append(str(checked_denom))
    if conditional:
        return None, "conditional_nonzero_denominator", conditional
    return True, "ok", []


def _verify_progression(request: VerificationRequest) -> VerificationResult:
    """Verify A.P., G.P., H.P., or 'none of these' progression claims deterministically."""
    req_id = request.request_id
    sequence_terms = list(request.sequence_terms)
    if len(sequence_terms) < 3 and request.expression and "," in request.expression:
        sequence_terms = [t.strip() for t in request.expression.split(",") if t.strip()]
    if len(sequence_terms) < 3:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason="Progression verification requires at least 3 sequence terms.",
            proposed_answer=request.proposed_answer,
        )

    claimed = _normalize_progression_label(request.proposed_answer)
    if claimed is None:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=(
                f"Unrecognized progression classification '{request.proposed_answer}'."
            ),
            expression=", ".join(sequence_terms),
            proposed_answer=request.proposed_answer,
        )

    pos_syms = {s.strip() for s in request.positive_symbols if _is_allowed_symbol(s.strip())}
    parsed_terms: list[sp.Expr] = []
    parsed_eqs: list[sp.Eq] = []
    all_symbols: dict[str, sp.Symbol] = {}
    subs_map: dict[sp.Symbol, sp.Expr] = {}
    try:
        for raw_term in sequence_terms:
            term_expr, t_syms = safe_parse_expression(raw_term)
            parsed_terms.append(term_expr)
            all_symbols.update(t_syms)

        for eq_str in request.equations:
            parts = eq_str.split("=")
            if len(parts) != 2:
                raise UnsafeExpressionError(
                    f"Each constraint equation must contain exactly one '=' sign: '{eq_str}'."
                )
            lhs, lhs_syms = safe_parse_expression(parts[0])
            rhs, rhs_syms = safe_parse_expression(parts[1])
            all_symbols.update(lhs_syms)
            all_symbols.update(rhs_syms)
            parsed_eqs.append(sp.Eq(lhs, rhs))

        for var_name, raw_val in request.substitutions.items():
            if not _is_allowed_symbol(var_name):
                raise UnsafeExpressionError(f"Variable '{var_name}' is not allowed.")
            val_expr, _ = safe_parse_expression(raw_val)
            subs_map[sp.Symbol(var_name)] = val_expr
    except UnsafeExpressionError as exc:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=str(exc),
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
        )

    # Check denominators BEFORE applying constraints or simplifying terms.
    denom_ok, denom_reason, bad_denoms = _check_denominators(
        parsed_terms, pos_syms, subs_map or None
    )
    if denom_ok is False:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=f"Zero denominator detected in sequence term(s): {', '.join(bad_denoms)}.",
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
            details={"reason_code": denom_reason, "denominators": bad_denoms},
        )
    if denom_ok is None:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=(
                "Cannot establish nonzero denominator(s) for sequence terms: "
                f"{', '.join(bad_denoms)}. Provide explicit positivity assumptions."
            ),
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
            details={"reason_code": denom_reason, "denominators": bad_denoms, "conditional": True},
        )

    # Apply explicit symbol substitutions or solve constraining equations.
    constraint_subs: dict[sp.Symbol, sp.Expr] = dict(subs_map)
    if parsed_eqs:
        eq_check_vars = list(all_symbols.values())
        if constraint_subs:
            for eq_str, eq_obj in zip(request.equations, parsed_eqs, strict=True):
                eq_ok, eq_detail = _expressions_equal(
                    eq_obj.lhs.subs(constraint_subs),
                    eq_obj.rhs.subs(constraint_subs),
                    request.tolerance,
                )
                if eq_ok is not True:
                    return VerificationResult(
                        request_id=req_id,
                        status=(
                            VerificationStatus.INCORRECT
                            if eq_ok is False
                            else VerificationStatus.UNVERIFIABLE
                        ),
                        method=VerificationMethod.SYMPY_PROGRESSION,
                        reason=f"Constraint equation '{eq_str}' is not satisfied.",
                        expression=", ".join(request.sequence_terms),
                        proposed_answer=request.proposed_answer,
                        details={"comparison": eq_detail},
                    )
        else:
            try:
                solutions = sp.solve(parsed_eqs, eq_check_vars, dict=True)
            except Exception as exc:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_PROGRESSION,
                    reason=f"Could not solve constraint equations ({type(exc).__name__}).",
                    expression=", ".join(request.sequence_terms),
                    proposed_answer=request.proposed_answer,
                )
            if not solutions:
                return VerificationResult(
                    request_id=req_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.SYMPY_PROGRESSION,
                    reason="No symbolic solution found for constraint equations.",
                    expression=", ".join(request.sequence_terms),
                    proposed_answer=request.proposed_answer,
                )
            constraint_subs = solutions[0]

    # Re-check denominators after applying constraint substitutions.
    if constraint_subs:
        post_ok, post_reason, post_bad = _check_denominators(
            parsed_terms, pos_syms, constraint_subs
        )
        if post_ok is False:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_PROGRESSION,
                reason=f"Zero denominator detected after applying constraints: {', '.join(post_bad)}.",
                expression=", ".join(request.sequence_terms),
                proposed_answer=request.proposed_answer,
                details={"reason_code": post_reason, "denominators": post_bad},
            )

    eval_terms = [sp.simplify(t.subs(constraint_subs)) if constraint_subs else sp.simplify(t) for t in parsed_terms]

    # 1. Check Arithmetic Progression (A.P.): equal consecutive differences.
    diffs = [sp.simplify(eval_terms[i + 1] - eval_terms[i]) for i in range(len(eval_terms) - 1)]
    is_ap = all(sp.simplify(d - diffs[0]) == 0 for d in diffs[1:])

    # 2. Check Geometric Progression (G.P.): equal consecutive ratios (terms provably nonzero).
    # Check nonzeroness against the original terms (e.g., 1/(a*b*c) with a,b,c,d > 0) before
    # linear substitutions introduce minus signs like (2*c - d) that obscure positivity.
    all_terms_nonzero = all(
        _is_nonzero_expr(orig_t, pos_syms) is True or _is_nonzero_expr(eval_t, pos_syms) is True
        for orig_t, eval_t in zip(parsed_terms, eval_terms, strict=True)
    )
    ratios: list[sp.Expr] = []
    is_gp: bool | None = None
    if all_terms_nonzero:
        ratios = [sp.simplify(eval_terms[i + 1] / eval_terms[i]) for i in range(len(eval_terms) - 1)]
        is_gp = all(sp.simplify(r - ratios[0]) == 0 for r in ratios[1:])

    # 3. Check Harmonic Progression (H.P.): reciprocals form A.P. (terms provably nonzero).
    is_hp: bool | None = None
    if all_terms_nonzero:
        recip = [sp.simplify(1 / t) for t in eval_terms]
        recip_diffs = [sp.simplify(recip[i + 1] - recip[i]) for i in range(len(recip) - 1)]
        is_hp = all(sp.simplify(d - recip_diffs[0]) == 0 for d in recip_diffs[1:])

    details: dict[str, Any] = {
        "terms": [str(t) for t in eval_terms],
        "differences": [str(d) for d in diffs],
        "ratios": [str(r) for r in ratios] if ratios else None,
        "is_ap": is_ap,
        "is_gp": is_gp,
        "is_hp": is_hp,
        "claimed_classification": claimed,
        "positive_symbols": sorted(pos_syms),
    }

    if claimed == "ap":
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if is_ap else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=(
                "Consecutive differences are equal; sequence is an A.P."
                if is_ap
                else "Consecutive differences are NOT equal; sequence is not an A.P."
            ),
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
            details=details,
        )

    if claimed == "gp":
        if is_gp is None:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_PROGRESSION,
                reason="Cannot verify G.P. because nonzero terms cannot be guaranteed.",
                expression=", ".join(request.sequence_terms),
                proposed_answer=request.proposed_answer,
                details=details,
            )
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if is_gp else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=(
                "Consecutive ratios are equal; sequence is a G.P."
                if is_gp
                else "Consecutive ratios are NOT equal; sequence is not a G.P."
            ),
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
            details=details,
        )

    if claimed == "hp":
        if is_hp is None:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_PROGRESSION,
                reason="Cannot verify H.P. because nonzero terms cannot be guaranteed.",
                expression=", ".join(request.sequence_terms),
                proposed_answer=request.proposed_answer,
                details=details,
            )
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.VERIFIED if is_hp else VerificationStatus.INCORRECT,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason=(
                "Reciprocals have equal consecutive differences; sequence is an H.P."
                if is_hp
                else "Reciprocals do NOT form an A.P.; sequence is not an H.P."
            ),
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
            details=details,
        )

    if claimed == "none":
        if is_ap or is_gp is True or is_hp is True:
            matched = "A.P." if is_ap else ("G.P." if is_gp is True else "H.P.")
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.INCORRECT,
                method=VerificationMethod.SYMPY_PROGRESSION,
                reason=(
                    f"Claim '{request.proposed_answer}' is FALSE; sequence is a valid {matched}."
                ),
                expression=", ".join(request.sequence_terms),
                proposed_answer=request.proposed_answer,
                details=details,
            )
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_PROGRESSION,
            reason="Cannot exhaustively verify 'none of these' without checking all alternative classifications.",
            expression=", ".join(request.sequence_terms),
            proposed_answer=request.proposed_answer,
            details=details,
        )

    return VerificationResult(
        request_id=req_id,
        status=VerificationStatus.UNVERIFIABLE,
        method=VerificationMethod.SYMPY_PROGRESSION,
        reason=f"Progression classification '{claimed}' is not deterministically supported.",
        expression=", ".join(request.sequence_terms),
        proposed_answer=request.proposed_answer,
        details=details,
    )


def _verify_multi_equation(request: VerificationRequest) -> VerificationResult:
    """Verify multiple independent equations with optional substitutions or target check."""
    req_id = request.request_id
    if not request.target_expression and _is_classification_answer(request.proposed_answer):
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason=(
                "Supporting equations alone cannot verify a categorical/classification answer "
                f"('{request.proposed_answer}'). Use check_type='progression' to verify the "
                "actual mathematical property."
            ),
            expression="; ".join(request.equations) if request.equations else request.equation,
            proposed_answer=request.proposed_answer,
        )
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

    # Separate explicit nonzero constraints (e.g. "q != 0") from equality constraints.
    eq_only_list = [e for e in raw_equations if "!=" not in e]
    nonzero_exprs = _extract_nonzero_expressions(raw_equations)
    raw_equations = eq_only_list

    if not raw_equations:
        return VerificationResult(
            request_id=req_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.SYMPY_MULTI_EQUATION,
            reason="No equality equations provided for multi_equation verification.",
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
        extra_syms = evaluated_target.free_symbols - proposed_expr.free_symbols
        if extra_syms:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=(
                    "Constraints are insufficient to uniquely determine the target expression; "
                    f"unresolved symbol(s): {', '.join(sorted(s.name for s in extra_syms))}."
                ),
                expression="; ".join(raw_equations),
                proposed_answer=request.proposed_answer,
                details={
                    "target": request.target_expression,
                    "evaluated": str(evaluated_target),
                    "unresolved_symbols": sorted(s.name for s in extra_syms),
                },
            )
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

    if request.check_type == "progression":
        return _verify_progression(request)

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

        # Q19: Guard against silently cancelling potentially zero symbolic denominators.
        # Inspect unsimplified AST division operands BEFORE SymPy simplifies F/F away.
        pos_syms = {s.strip() for s in request.positive_symbols if _is_allowed_symbol(s.strip())}
        nonzero_exprs = _extract_nonzero_expressions(request.equations)
        raw_divisors: list[sp.Expr] = []
        for raw_expr in (request.expression, request.proposed_answer):
            raw_divisors.extend(_collect_ast_divisors(raw_expr))
        denom_ok = True
        denom_reason = "ok"
        bad_denoms: list[str] = []
        if raw_divisors:
            conditional_divs: list[str] = []
            for div_expr in raw_divisors:
                nz = _is_nonzero_expr(
                    div_expr,
                    pos_syms,
                    nonzero_exprs,
                    allow_real_poly_nonzero=True,
                )
                if nz is False:
                    denom_ok = False
                    denom_reason = "zero_denominator"
                    bad_denoms = [str(sp.simplify(div_expr))]
                    break
                if nz is None:
                    denom_str = str(sp.simplify(div_expr))
                    if denom_str not in conditional_divs:
                        conditional_divs.append(denom_str)
            if denom_ok is True and conditional_divs:
                denom_ok = None
                denom_reason = "conditional_nonzero_denominator"
                bad_denoms = conditional_divs
        else:
            denom_ok, denom_reason, bad_denoms = _check_denominators(
                [ref_expr, prop_expr], pos_syms
            )
        if denom_ok is False:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_EQUIVALENCE,
                reason=f"Zero denominator detected: {', '.join(bad_denoms)}.",
                expression=request.expression,
                proposed_answer=request.proposed_answer,
                details={"reason_code": denom_reason, "denominators": bad_denoms},
            )
        if denom_ok is None:
            cond_equal, cond_detail = _expressions_equal(ref_expr, prop_expr, request.tolerance)
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_EQUIVALENCE,
                reason=(
                    "Equivalence holds only conditionally when denominator(s) are nonzero: "
                    f"{', '.join(bad_denoms)}."
                    if cond_equal is True
                    else "Cannot establish nonzero denominator(s) for equivalence check: "
                    f"{', '.join(bad_denoms)}."
                ),
                expression=request.expression,
                proposed_answer=request.proposed_answer,
                details={
                    "reason_code": denom_reason,
                    "denominators": bad_denoms,
                    "conditional": True,
                    "conditional_match": cond_equal,
                    "comparison": cond_detail,
                },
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
            # Parse proposed answer and substitution values FIRST using the strict parser
            # so substitution values cannot smuggle symbolic exponents or bypass limits.
            val, _ = safe_parse_expression(request.proposed_answer)
            var_sym = sp.Symbol(request.variable)
            subs_map: dict[sp.Symbol, sp.Expr] = {var_sym: val}
            for k, raw_v in request.substitutions.items():
                if not _is_allowed_symbol(k):
                    raise UnsafeExpressionError(f"Substitution variable '{k}' is not allowed.")
                k_val, _ = safe_parse_expression(raw_v)
                subs_map[sp.Symbol(k)] = k_val
            lhs, _ = _safe_parse_expression_for_substitution(parts[0], subs_map)
            rhs, _ = _safe_parse_expression_for_substitution(parts[1], subs_map)
            lhs_sub = lhs.subs(subs_map)
            rhs_sub = rhs.subs(subs_map)
            _validate_substituted_log_domains(lhs_sub)
            _validate_substituted_log_domains(rhs_sub)
        except UnsafeExpressionError as exc:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason=str(exc),
                expression=request.equation,
                proposed_answer=request.proposed_answer,
            )

        # Q14: Never treat unresolved symbols as proof of an incorrect answer.
        unresolved = sorted(sym.name for sym in (lhs_sub.free_symbols | rhs_sub.free_symbols))
        if unresolved:
            return VerificationResult(
                request_id=req_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.SYMPY_SUBSTITUTION,
                reason=(
                    "Unresolved symbol(s) remain after substitution: "
                    f"{', '.join(unresolved)}. Provide all required substitutions."
                ),
                expression=request.equation,
                proposed_answer=request.proposed_answer,
                details={
                    "variable": request.variable,
                    "unresolved_symbols": unresolved,
                    "applied_substitutions": {k: str(v) for k, v in request.substitutions.items()},
                },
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
            details={
                "comparison": detail,
                "variable": request.variable,
                "applied_substitutions": {k: str(v) for k, v in request.substitutions.items()},
            },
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
