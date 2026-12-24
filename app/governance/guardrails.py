"""Domain guardrails for extraction validity, reasoning status, and SymPy verification."""

import math
import re
from typing import Any

import sympy as sp

from app.extraction.schemas import ExtractionResponse, QuestionType
from app.governance.schemas import GovernanceDecision, GuardrailFinding
from app.reasoning.schemas import ReasoningResponse, SolutionStatus
from app.schemas.classification import QuestionClassification, VerificationApplicability
from app.verification.schemas import (
    VerificationMethod,
    VerificationResult,
    VerificationStatus,
)
from app.verification.sympy_verifier import UnsafeExpressionError, safe_parse_expression

_QUANT_SUBJECT_MARKERS: tuple[str, ...] = (
    "math",
    "algebra",
    "calculus",
    "geometry",
    "trigonometry",
    "arithmetic",
    "statistics",
    "probability",
    "sequence",
    "series",
    "number theory",
    "quantitative",
    "combinatorics",
)

_NON_QUANT_FACTUAL_SUBJECT_MARKERS: tuple[str, ...] = (
    "history",
    "geography",
    "civics",
    "literature",
    "english",
    "language",
    "general knowledge",
    "general",
)

_CONCEPTUAL_PROSE_START_RE = re.compile(
    r"^\s*(?:explain|define|describe|distinguish between|compare|state why|why do|why does|why is|why are)\b",
    re.IGNORECASE,
)

# Phrases that contain math-adjacent keywords ("average", "speed", "rate") in
# non-quantitative CS/chemistry prose.
_FALSE_FRIEND_MATH_TERMS_RE = re.compile(
    r"\b(?:average|worst|best)-case\b|\baverage\s+lookup\b|\bspeed\s+up\b|\btime\s+complexity\b|\bspace\s+complexity\b",
    re.IGNORECASE,
)

_FACTUAL_NUMERICAL_RE = re.compile(
    r"\b(?:in what year|which year|when did|how many continents|how many permanent members|"
    r"how many states|how many countries|how many planets)\b",
    re.IGNORECASE,
)

_MULTI_PART_QUANT_RE = re.compile(
    r"(\bfind\s+(?:the\s+)?(?:[a-z]+\s+){0,2}(?:total|mean|average|sum|range|perimeter|area|volume|diagonal|difference)\b"
    r"|\bhow many\b.*\b(?:after|in)\s+\d+\s*(?:hours?|hrs?|minutes?|min|days?|years?|months?|seconds?|sec)\b"
    r"|\bdoubles?\s+every\b"
    r"|\bexponential(?:ly)?\s+growth\b)",
    re.IGNORECASE,
)

_MATH_QUESTION_RE = re.compile(
    r"(\bfind the (sum|value|product|ratio|root|roots|term|number|average|mean|median|mode|area|volume|perimeter|circumference|derivative|integral|limit|probability|speed|distance|time|interest|profit|loss|discount|percentage|rate)\b"
    r"|\bwhich term\b"
    r"|\bhow many\s+(?:ways|times|terms|numbers|integers|digits|arrangements|combinations|permutations|hours|minutes|seconds|days|months|years|meters?|km|cm|mm|liters?|kg|grams?|percent)\b"
    r"|\bhow many\b.*\b(?:possible|distinct|different|arrange|choose|select|form|total|left|remain)\b"
    r"|\b(?:probability|combinations?|permutations?|average|mean|median|variance|standard deviation|ratio|proportion|percent(?:age)?|profit|loss|discount|simple interest|compound interest|interest rate|speed|velocity|acceleration)\b"
    r"|\b(?:travels?|covers?)\b.*\b(?:km|m|miles?|hours?|hrs?|minutes?|min|seconds?|sec)\b"
    r"|\bconvert\b.*\b(?:km|m|cm|mm|kg|g|mg|hours?|min|sec|liters?|ml|celsius|fahrenheit|meters?|feet|inches?|miles?)\b"
    r"|\bsolve\b"
    r"|\bevaluate\b"
    r"|\bsimplify\b"
    r"|\bcalculate\b"
    r"|\bcompute\b"
    r"|\b[0-9]+\s*[\+\-\*/\^=]\s*[0-9a-zA-Z(]"
    r"|\d\s*%)",
    re.IGNORECASE,
)

_PROGRESSION_ALIASES: dict[str, str] = {
    "a.p.": "ap",
    "a.p": "ap",
    "ap": "ap",
    "arithmetic progression": "ap",
    "g.p.": "gp",
    "g.p": "gp",
    "gp": "gp",
    "geometric progression": "gp",
    "a.g.p.": "agp",
    "a.g.p": "agp",
    "agp": "agp",
    "h.p.": "hp",
    "h.p": "hp",
    "hp": "hp",
    "harmonic progression": "hp",
    "none of these": "none",
    "none of the above": "none",
    "neither": "none",
}

_ORDINAL_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*(?:st|nd|rd|th)$", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"[₹$€£]")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_LABEL_PREFIX_RE = re.compile(r"^\s*\d*\s*[\(\[]?\s*([a-zA-Z0-9]+)\s*[\)\]\.:]?\s*$")


def classify_verification_applicability(
    extraction: ExtractionResponse | None,
    *,
    reasoning_classification: QuestionClassification | None = None,
) -> VerificationApplicability:
    """Independently classify whether deterministic verification applies.

    Trust boundary:
    - Never trusts `suggested_check_type`.
    - Never allows a model-proposed `NOT_APPLICABLE` label to override hard
      mathematical expressions or strong quantitative calculation cues.
    """
    if extraction is None:
        return VerificationApplicability.UNCERTAIN

    q = extraction.extraction
    text = (q.question_text or "").strip()
    subject = (q.subject or "").strip().lower()
    is_uncertain_ext = bool(q.has_uncertainty or extraction.uncertainty.has_uncertainty)
    is_multi_part = bool(re.search(r"\([a-d]\)", text, re.IGNORECASE))

    # 1. Explicit mathematical expressions are hard deterministic evidence.
    if q.mathematical_expressions:
        return (
            VerificationApplicability.PARTIALLY_APPLICABLE
            if is_multi_part
            else VerificationApplicability.REQUIRED
        )

    # 2. Uncertain/occluded inputs without explicit expressions stay UNCERTAIN
    #    (handled conservatively by extraction uncertainty -> REVIEW).
    if is_uncertain_ext:
        return VerificationApplicability.UNCERTAIN

    # 3. Neutralize math-adjacent prose false friends before regex matching.
    cleaned_text = _FALSE_FRIEND_MATH_TERMS_RE.sub(" ", text)

    # 4. Pure conceptual prose ("Explain...", "Define...", "Why do catalysts speed up...")
    #    with no explicit calculation verb is not deterministically verifiable.
    has_calc_verb = bool(
        re.search(r"\b(?:solve|evaluate|simplify|calculate|compute|find the (?:sum|value|product|ratio|root|roots|term|number|average|mean|median|mode|area|volume|perimeter|circumference|derivative|integral|limit|probability|speed|distance|time|interest|profit|loss|discount|percentage|rate|total|range|difference))\b", cleaned_text, re.IGNORECASE)
    )
    if _CONCEPTUAL_PROSE_START_RE.search(cleaned_text) and not has_calc_verb:
        return VerificationApplicability.NOT_APPLICABLE

    # 5. Factual year/count questions on non-quant subjects are not math verification tasks.
    is_non_quant_subject = any(m in subject for m in _NON_QUANT_FACTUAL_SUBJECT_MARKERS)
    if _FACTUAL_NUMERICAL_RE.search(cleaned_text) and not has_calc_verb:
        return VerificationApplicability.NOT_APPLICABLE

    # 6. Multi-part / table / mixed quantitative sub-parts.
    if _MULTI_PART_QUANT_RE.search(cleaned_text):
        return (
            VerificationApplicability.PARTIALLY_APPLICABLE
            if is_multi_part
            else VerificationApplicability.REQUIRED
        )

    # 7. General quantitative wording / equations / units (Stage A protections preserved).
    if cleaned_text and _MATH_QUESTION_RE.search(cleaned_text):
        return (
            VerificationApplicability.PARTIALLY_APPLICABLE
            if is_multi_part
            else VerificationApplicability.REQUIRED
        )

    # 8. Numerical question type on non-factual subjects.
    if q.question_type == QuestionType.NUMERICAL and not is_non_quant_subject:
        return VerificationApplicability.REQUIRED

    # 9. Explicitly quantitative subjects (note: blanket "physics" removed so
    #    conceptual physics MCQs/explanations are not misclassified).
    if subject and any(marker in subject for marker in _QUANT_SUBJECT_MARKERS):
        return VerificationApplicability.REQUIRED

    # 10. Consider non-authoritative classification proposal only as additive evidence
    #     when deterministic checks did not establish applicability.
    proposed = reasoning_classification or q.classification
    if proposed is not None:
        if proposed.proposed_applicability in (
            VerificationApplicability.REQUIRED,
            VerificationApplicability.PARTIALLY_APPLICABLE,
        ):
            return proposed.proposed_applicability
        if proposed.proposed_applicability == VerificationApplicability.UNCERTAIN:
            return VerificationApplicability.UNCERTAIN

    return VerificationApplicability.NOT_APPLICABLE


def is_verification_applicable(
    extraction: ExtractionResponse | None,
    *,
    reasoning_classification: QuestionClassification | None = None,
) -> bool:
    """Independently determine whether deterministic verification is required.

    Backward-compatible boolean wrapper over `classify_verification_applicability()`.
    Never trusts the reasoning LLM's `suggested_check_type` or allows a model
    classification to bypass deterministic mathematical checks.
    """
    verdict = classify_verification_applicability(
        extraction,
        reasoning_classification=reasoning_classification,
    )
    return verdict in (
        VerificationApplicability.REQUIRED,
        VerificationApplicability.PARTIALLY_APPLICABLE,
        VerificationApplicability.UNCERTAIN,
    )


def _normalize_mcq_label(label: str) -> str:
    cleaned = label.strip().lower()
    match = _LABEL_PREFIX_RE.match(cleaned)
    if match:
        return match.group(1)
    return cleaned.strip("()[].,: ")


def _normalize_answer_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    cleaned_no_dot = cleaned.rstrip(".")
    if cleaned in _PROGRESSION_ALIASES:
        return _PROGRESSION_ALIASES[cleaned]
    if cleaned_no_dot in _PROGRESSION_ALIASES:
        return _PROGRESSION_ALIASES[cleaned_no_dot]
    return cleaned_no_dot


def _preprocess_scalar_math(text: str) -> str:
    cleaned = text.strip()
    cleaned = _CURRENCY_RE.sub("", cleaned).strip()
    cleaned = _THOUSANDS_COMMA_RE.sub("", cleaned)
    ord_match = _ORDINAL_RE.match(cleaned)
    if ord_match:
        cleaned = ord_match.group(1)
    if cleaned.endswith("%"):
        inner = cleaned[:-1].strip()
        if inner:
            cleaned = f"({inner})/100"
    return cleaned


def _safe_parse_value(text: str) -> list[sp.Expr] | None:
    """Parse a scalar or comma-separated tuple of math values via the strict AST allowlist."""
    if not text or not text.strip():
        return None
    # Strip thousands commas first so "₹ 7,900,000" is not split as a tuple.
    pre_currency = _CURRENCY_RE.sub("", text.strip()).strip()
    collapsed = _THOUSANDS_COMMA_RE.sub("", pre_currency)
    parts = [p.strip() for p in collapsed.split(",")] if "," in collapsed else [collapsed]
    if not parts or any(not p for p in parts):
        return None
    parsed: list[sp.Expr] = []
    for part in parts:
        candidate = _preprocess_scalar_math(part)
        try:
            expr, _ = safe_parse_expression(candidate)
        except UnsafeExpressionError:
            return None
        parsed.append(expr)
    return parsed


def _values_match(left: str, right: str, tolerance: float = 1e-6) -> bool | None:
    """Compare two answer strings deterministically without fuzzy matching.

    Returns True (provably equal), False (provably unequal), or None (unparseable/ambiguous).
    """
    norm_l = _normalize_answer_text(left)
    norm_r = _normalize_answer_text(right)
    if not norm_l or not norm_r:
        return None
    if norm_l == norm_r:
        return True
    # If both normalize to known distinct progression/category labels, reject deterministically.
    if norm_l in _PROGRESSION_ALIASES.values() and norm_r in _PROGRESSION_ALIASES.values():
        return norm_l == norm_r

    parsed_l = _safe_parse_value(left)
    parsed_r = _safe_parse_value(right)
    if parsed_l is None or parsed_r is None:
        return None
    if len(parsed_l) != len(parsed_r):
        return False

    for expr_l, expr_r in zip(parsed_l, parsed_r, strict=True):
        try:
            diff = sp.simplify(expr_l - expr_r)
            if diff == 0:
                continue
            if not diff.free_symbols:
                num = complex(diff.evalf())
                if abs(num.imag) <= tolerance and abs(num.real) <= tolerance:
                    continue
                return False
            return False
        except Exception:
            return None
    return True


def evaluate_extraction_guardrail(
    extraction: ExtractionResponse | None,
    *,
    invalid_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    uncertain_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Evaluate extraction validity and OCR uncertainty without trusting model confidence."""
    if extraction is None:
        return GuardrailFinding(
            guardrail_name="extraction_validity",
            passed=False,
            recommended_decision=invalid_decision,
            reason="Extraction result is missing.",
        )

    if not extraction.extraction.question_text.strip() or not extraction.validation.is_valid:
        return GuardrailFinding(
            guardrail_name="extraction_validity",
            passed=False,
            recommended_decision=invalid_decision,
            reason="Extracted question is empty or failed deterministic validation.",
        )

    if (
        extraction.validation.needs_review
        or extraction.status == "needs_review"
        or extraction.uncertainty.has_uncertainty
    ):
        return GuardrailFinding(
            guardrail_name="extraction_validity",
            passed=False,
            recommended_decision=uncertain_decision,
            reason=(
                extraction.uncertainty.summary
                or "Extraction reported OCR uncertainty or incomplete fields."
            ),
        )

    return GuardrailFinding(
        guardrail_name="extraction_validity",
        passed=True,
        recommended_decision=GovernanceDecision.PASS,
        reason="Extraction is valid with no reported uncertainty.",
    )


def evaluate_reasoning_guardrail(
    reasoning: ReasoningResponse | None,
    *,
    non_solved_decision: GovernanceDecision = GovernanceDecision.REVIEW,
    missing_decision: GovernanceDecision = GovernanceDecision.BLOCK,
) -> GuardrailFinding:
    """Evaluate reasoning completeness and ambiguity independently of LLM self-confidence."""
    if reasoning is None:
        return GuardrailFinding(
            guardrail_name="reasoning_status",
            passed=False,
            recommended_decision=missing_decision,
            reason="Reasoning result is missing.",
        )

    if reasoning.solution_status != SolutionStatus.SOLVED:
        return GuardrailFinding(
            guardrail_name="reasoning_status",
            passed=False,
            recommended_decision=non_solved_decision,
            reason=f"Reasoning status is '{reasoning.solution_status.value}'.",
        )

    if reasoning.uncertainty_inherited:
        return GuardrailFinding(
            guardrail_name="reasoning_status",
            passed=False,
            recommended_decision=non_solved_decision,
            reason="Reasoning inherited OCR uncertainty from extraction.",
        )

    return GuardrailFinding(
        guardrail_name="reasoning_status",
        passed=True,
        recommended_decision=GovernanceDecision.PASS,
        reason="Reasoning completed cleanly with no inherited uncertainty.",
    )


def evaluate_verification_guardrail(
    verification: VerificationResult | None,
    *,
    extraction: ExtractionResponse | None = None,
    incorrect_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    unverifiable_applicable_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Evaluate SymPy deterministic verification status.

    Rules:
    - INCORRECT -> BLOCK (configurable)
    - UNVERIFIABLE when verification is applicable -> REVIEW (configurable)
    - UNVERIFIABLE when verification is NOT applicable -> PASS (must not trigger REVIEW)
    - VERIFIED -> PASS
    When `extraction` is supplied, applicability is ALWAYS determined independently
    from the extracted question — ignoring any untrusted `details["applicable"]` flag.
    """
    if verification is None:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=False,
            recommended_decision=unverifiable_applicable_decision,
            reason="Verification result is missing.",
        )

    if verification.status == VerificationStatus.VERIFIED:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="Answer passed deterministic SymPy verification.",
        )

    if verification.status == VerificationStatus.INCORRECT:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=False,
            recommended_decision=incorrect_decision,
            reason=f"Deterministic SymPy verification returned INCORRECT: {verification.reason}",
        )

    # UNVERIFIABLE: determine applicability independently when extraction is available.
    applicable = (
        is_verification_applicable(extraction)
        if extraction is not None
        else bool(verification.details.get("applicable", True))
    )
    if applicable is False:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="Deterministic verification not applicable for this question type.",
            metadata={"applicable": False},
        )

    return GuardrailFinding(
        guardrail_name="deterministic_verification",
        passed=False,
        recommended_decision=unverifiable_applicable_decision,
        reason=(
            f"Verification was applicable but returned UNVERIFIABLE: {verification.reason}"
        ),
        metadata={"applicable": True},
    )


_VALID_COMPARISONS: frozenset[str] = frozenset({"symbolic_zero", "numeric_tolerance"})


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def evaluate_final_answer_coverage_guardrail(
    reasoning: ReasoningResponse | None,
    verification: VerificationResult | None,
    *,
    uncovered_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Ensure a VERIFIED outcome has method-specific structured proof covering the final answer."""
    if verification is None or verification.status != VerificationStatus.VERIFIED:
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="Final-answer coverage check deferred (verification is not VERIFIED).",
            metadata={"checked": False},
        )

    proposed_final = (
        reasoning.reasoning.proposed_final_answer
        if reasoning is not None
        else None
    )
    if not proposed_final or not proposed_final.strip():
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason="Cannot confirm verification coverage because proposed_final_answer is empty.",
        )

    if not verification.proposed_answer or not verification.proposed_answer.strip():
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason="Verification result does not record the proposed_answer it checked.",
        )

    answer_match = _values_match(verification.proposed_answer, proposed_final)
    if answer_match is not True:
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason=(
                "Verified value "
                f"'{verification.proposed_answer}' does not cover proposed_final_answer "
                f"'{proposed_final}'."
            ),
        )

    details = verification.details if isinstance(verification.details, dict) else {}
    method = verification.method

    if method == VerificationMethod.SYMPY_EQUIVALENCE:
        if (
            verification.expression
            and verification.expression.strip()
            and details.get("comparison") in _VALID_COMPARISONS
        ):
            return GuardrailFinding(
                guardrail_name="final_answer_coverage",
                passed=True,
                recommended_decision=GovernanceDecision.PASS,
                reason="Equivalence verification confirmed comparison against the final answer.",
            )
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason="Equivalence verification is missing required comparison evidence.",
        )

    if method == VerificationMethod.SYMPY_SUBSTITUTION:
        variable = details.get("variable")
        applied_subs = details.get("applied_substitutions")
        if (
            verification.expression
            and verification.expression.strip()
            and isinstance(variable, str)
            and variable.strip()
            and details.get("comparison") in _VALID_COMPARISONS
            and isinstance(applied_subs, dict)
        ):
            return GuardrailFinding(
                guardrail_name="final_answer_coverage",
                passed=True,
                recommended_decision=GovernanceDecision.PASS,
                reason="Substitution verification confirmed evaluated comparison for the final answer.",
            )
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason="Substitution verification is missing required substitution/comparison evidence.",
        )

    if method == VerificationMethod.SYMPY_NUMERIC:
        expected = details.get("expected")
        proposed_num = details.get("proposed")
        tolerance = details.get("tolerance")
        if (
            verification.expression
            and verification.expression.strip()
            and _is_finite_real(expected)
            and _is_finite_real(proposed_num)
            and _is_finite_real(tolerance)
            and float(tolerance) > 0.0
            and math.isclose(
                float(expected),
                float(proposed_num),
                rel_tol=float(tolerance),
                abs_tol=float(tolerance),
            )
        ):
            return GuardrailFinding(
                guardrail_name="final_answer_coverage",
                passed=True,
                recommended_decision=GovernanceDecision.PASS,
                reason="Numeric verification confirmed expected/proposed values within tolerance.",
            )
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason="Numeric verification is missing required evaluated numeric comparison evidence.",
        )

    if method == VerificationMethod.SYMPY_PROGRESSION:
        terms = details.get("terms")
        claimed = details.get("claimed_classification")
        expected_claim = _normalize_answer_text(proposed_final)
        flag_map = {
            "ap": ("is_ap", "differences"),
            "gp": ("is_gp", "ratios"),
            "hp": ("is_hp", None),
        }
        if (
            isinstance(terms, list)
            and len(terms) >= 3
            and isinstance(claimed, str)
            and claimed in flag_map
            and claimed == expected_claim
        ):
            flag_key, seq_key = flag_map[claimed]
            has_seq_evidence = (
                seq_key is None
                or (isinstance(details.get(seq_key), list) and len(details[seq_key]) >= 2)
            )
            if details.get(flag_key) is True and has_seq_evidence:
                return GuardrailFinding(
                    guardrail_name="final_answer_coverage",
                    passed=True,
                    recommended_decision=GovernanceDecision.PASS,
                    reason="Progression verification confirmed the claimed sequence property.",
                )
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason="Progression verification is missing required sequence-property evidence.",
        )

    if method == VerificationMethod.SYMPY_MULTI_EQUATION:
        target = details.get("target")
        comparison = details.get("comparison")
        if isinstance(target, str) and target.strip() and comparison in _VALID_COMPARISONS:
            return GuardrailFinding(
                guardrail_name="final_answer_coverage",
                passed=True,
                recommended_decision=GovernanceDecision.PASS,
                reason="Verification explicitly evaluated target_expression for the final answer.",
            )
        checks = details.get("checks")
        if isinstance(checks, list):
            has_target = any(
                isinstance(c, dict)
                and c.get("check") == "target_expression"
                and c.get("satisfied") is True
                and c.get("comparison") in _VALID_COMPARISONS
                for c in checks
            )
            has_derived_answer = any(
                isinstance(c, dict)
                and c.get("check") in ("derived_expression", "derived_symbol")
                and c.get("satisfied") is True
                and c.get("comparison") in _VALID_COMPARISONS
                and isinstance(c.get("claimed"), str)
                and _values_match(c["claimed"], proposed_final) is True
                for c in checks
            )
            if has_target or has_derived_answer:
                return GuardrailFinding(
                    guardrail_name="final_answer_coverage",
                    passed=True,
                    recommended_decision=GovernanceDecision.PASS,
                    reason="Multi-equation verification confirmed the final answer expression.",
                )
        return GuardrailFinding(
            guardrail_name="final_answer_coverage",
            passed=False,
            recommended_decision=uncovered_decision,
            reason=(
                "Verification checked only intermediate/supporting equations without "
                "verifying the proposed final answer."
            ),
        )

    return GuardrailFinding(
        guardrail_name="final_answer_coverage",
        passed=False,
        recommended_decision=uncovered_decision,
        reason=f"Verification method '{method.value}' lacks supported final-answer coverage evidence.",
    )


def evaluate_mcq_consistency_guardrail(
    extraction: ExtractionResponse | None,
    reasoning: ReasoningResponse | None,
    *,
    mismatch_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    ambiguous_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Deterministically verify selected_mcq_option text matches proposed_final_answer."""
    if extraction is None or reasoning is None:
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="MCQ consistency check skipped (missing extraction or reasoning).",
            metadata={"checked": False},
        )

    options = extraction.extraction.mcq_options
    selected_label = reasoning.reasoning.selected_mcq_option
    if not options or not selected_label or not selected_label.strip():
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="MCQ option consistency check not applicable.",
            metadata={"checked": False},
        )

    target_norm = _normalize_mcq_label(selected_label)
    matched_opt = next(
        (opt for opt in options if _normalize_mcq_label(opt.label) == target_norm),
        None,
    )
    if matched_opt is None:
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=False,
            recommended_decision=ambiguous_decision,
            reason=(
                f"Selected MCQ option '{selected_label}' does not match any extracted option label."
            ),
        )

    if matched_opt.is_uncertain or not matched_opt.text.strip():
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=False,
            recommended_decision=ambiguous_decision,
            reason=(
                f"Selected MCQ option '{matched_opt.label}' is marked uncertain or unreadable."
            ),
        )

    proposed_final = reasoning.reasoning.proposed_final_answer
    if not proposed_final or not proposed_final.strip():
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=False,
            recommended_decision=ambiguous_decision,
            reason=(
                "Cannot confirm MCQ option consistency because proposed_final_answer is empty."
            ),
        )

    cmp_result = _values_match(matched_opt.text, proposed_final)
    if cmp_result is True:
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason=(
                f"Selected MCQ option '{matched_opt.label}' ('{matched_opt.text}') "
                f"matches proposed_final_answer '{proposed_final}'."
            ),
        )
    if cmp_result is False:
        return GuardrailFinding(
            guardrail_name="mcq_option_consistency",
            passed=False,
            recommended_decision=mismatch_decision,
            reason=(
                f"Selected MCQ option '{matched_opt.label}' ('{matched_opt.text}') "
                f"contradicts proposed_final_answer '{proposed_final}'."
            ),
        )

    return GuardrailFinding(
        guardrail_name="mcq_option_consistency",
        passed=False,
        recommended_decision=ambiguous_decision,
        reason=(
            f"Could not deterministically compare MCQ option '{matched_opt.label}' "
            f"('{matched_opt.text}') with proposed_final_answer '{proposed_final}'."
        ),
    )


def evaluate_premise_provenance_guardrail(
    extraction: ExtractionResponse | None,
    verification: VerificationResult | None,
    *,
    ir_report: Any | None = None,
    ungrounded_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Evaluate premise provenance independently of answer accuracy.

    - Consumes typed Stage B2 `IRVerificationReport` when provided.
    - Detects unsupported, contradicted, uncertain, missing, and placeholder premises.
    - Detects INVALID_DEPENDENCY / UNSUPPORTED / UNVERIFIABLE claims and unresolved conditions.
    - Never turns missing provenance evidence into PASS on applicable math questions.
    - Never turns an unverifiable intermediate claim into INCORRECT/BLOCK.
    """
    if ir_report is not None:
        from app.verification.ir import QuestionVerificationStatus
        from app.verification.provenance import (
            AssumptionClassification,
            GroundingStatus,
            InferenceOutcomeStatus,
        )

        # 1. Check every premise grounding result.
        bad_premises = [
            f"{pr.premise_id}:{pr.status.value}"
            for pr in ir_report.premise_results
            if pr.status not in (GroundingStatus.EXACT, GroundingStatus.EQUIVALENT)
        ]
        if bad_premises:
            return GuardrailFinding(
                guardrail_name="premise_provenance",
                passed=False,
                recommended_decision=ungrounded_decision,
                reason=(
                    "One or more premises lack grounded source provenance: "
                    f"{', '.join(bad_premises)}."
                ),
                metadata={"bad_premises": bad_premises, "provenance_mode": "ir"},
            )

        # 2. Check for unsupported/contradicted assumptions.
        bad_assumptions = [
            f"{ar.assumption_id}:{ar.classification.value}"
            for ar in ir_report.assumption_results
            if ar.classification
            in (AssumptionClassification.UNSUPPORTED, AssumptionClassification.CONTRADICTED)
        ]
        if bad_assumptions:
            return GuardrailFinding(
                guardrail_name="premise_provenance",
                passed=False,
                recommended_decision=ungrounded_decision,
                reason=(
                    "One or more assumptions lack verified provenance: "
                    f"{', '.join(bad_assumptions)}."
                ),
                metadata={"bad_assumptions": bad_assumptions, "provenance_mode": "ir"},
            )

        # 3. Check claim dependency/inference integrity.
        bad_claims = [
            f"{cr.claim_id}:{cr.status.value}"
            for cr in ir_report.claim_results
            if cr.status
            in (
                InferenceOutcomeStatus.INVALID_DEPENDENCY,
                InferenceOutcomeStatus.UNSUPPORTED,
                InferenceOutcomeStatus.UNVERIFIABLE,
            )
        ]
        if bad_claims:
            return GuardrailFinding(
                guardrail_name="premise_provenance",
                passed=False,
                recommended_decision=ungrounded_decision,
                reason=(
                    "One or more claims have invalid dependencies or incomplete proof: "
                    f"{', '.join(bad_claims)}."
                ),
                metadata={"bad_claims": bad_claims, "provenance_mode": "ir"},
            )

        # 4. Check unresolved conditions.
        if ir_report.conditions_required:
            return GuardrailFinding(
                guardrail_name="premise_provenance",
                passed=False,
                recommended_decision=ungrounded_decision,
                reason=(
                    "Proof relies on unresolved condition(s): "
                    f"{', '.join(ir_report.conditions_required)}."
                ),
                metadata={
                    "conditions_required": list(ir_report.conditions_required),
                    "provenance_mode": "ir",
                },
            )

        # 5. If question_status is INCORRECT, let verification guardrail handle BLOCK;
        #    if UNVERIFIABLE (e.g., DAG error), require REVIEW.
        if ir_report.question_status == QuestionVerificationStatus.UNVERIFIABLE:
            return GuardrailFinding(
                guardrail_name="premise_provenance",
                passed=False,
                recommended_decision=ungrounded_decision,
                reason=f"IR verification could not establish provenance: {ir_report.reason}",
                metadata={"provenance_mode": "ir"},
            )

        return GuardrailFinding(
            guardrail_name="premise_provenance",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="All premises, assumptions, and claim dependencies are grounded and verified.",
            metadata={"provenance_mode": "ir"},
        )

    # No IR report present (legacy compatibility path before Stage B4 prompts emit IR).
    applicable = (
        is_verification_applicable(extraction)
        if extraction is not None
        else (
            True
            if verification is None
            else bool(verification.details.get("applicable", True))
        )
    )
    if not applicable:
        return GuardrailFinding(
            guardrail_name="premise_provenance",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="Premise provenance check not applicable for non-mathematical question.",
            metadata={"applicable": False},
        )

    if verification is None:
        return GuardrailFinding(
            guardrail_name="premise_provenance",
            passed=False,
            recommended_decision=ungrounded_decision,
            reason="Missing verification and provenance evidence for mathematical question.",
            metadata={"reason_code": "missing_provenance_evidence"},
        )

    details = verification.details if isinstance(verification.details, dict) else {}
    if details.get("premise_verified") is False:
        return GuardrailFinding(
            guardrail_name="premise_provenance",
            passed=False,
            recommended_decision=ungrounded_decision,
            reason="Legacy verification path does not establish grounded premise provenance.",
            metadata={"reason_code": "legacy_ungrounded_premises", "provenance_mode": "legacy"},
        )

    if verification.status == VerificationStatus.UNVERIFIABLE:
        return GuardrailFinding(
            guardrail_name="premise_provenance",
            passed=False,
            recommended_decision=ungrounded_decision,
            reason="Verification is UNVERIFIABLE; premise provenance is not established.",
            metadata={"reason_code": "unverified_provenance"},
        )

    return GuardrailFinding(
        guardrail_name="premise_provenance",
        passed=True,
        recommended_decision=GovernanceDecision.PASS,
        reason="Legacy compatibility mode: no IR report supplied.",
        metadata={"provenance_mode": "legacy_compatibility"},
    )


def evaluate_all_solve_guardrails(
    *,
    extraction: ExtractionResponse | None,
    reasoning: ReasoningResponse | None,
    verification: VerificationResult | None,
    stopped_early: bool = False,
    incorrect_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    unverifiable_applicable_decision: GovernanceDecision = GovernanceDecision.REVIEW,
    context: dict[str, Any] | None = None,
) -> list[GuardrailFinding]:
    """Run all domain guardrails applicable to the current solve outcome."""
    findings = [evaluate_extraction_guardrail(extraction)]
    if stopped_early:
        return findings
    ir_report = (context or {}).get("ir_report")
    findings.append(evaluate_reasoning_guardrail(reasoning))
    findings.append(
        evaluate_verification_guardrail(
            verification,
            extraction=extraction,
            incorrect_decision=incorrect_decision,
            unverifiable_applicable_decision=unverifiable_applicable_decision,
        )
    )
    findings.append(evaluate_final_answer_coverage_guardrail(reasoning, verification))
    findings.append(evaluate_mcq_consistency_guardrail(extraction, reasoning))
    findings.append(
        evaluate_premise_provenance_guardrail(
            extraction,
            verification,
            ir_report=ir_report,
            ungrounded_decision=unverifiable_applicable_decision,
        )
    )
    return findings
