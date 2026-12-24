"""Stage B2: Conservative source grounding, assumption provenance, and bounded inference core.

Central invariant:
Every fact used to establish the final answer must either be grounded in the
original ExtractedQuestion (via Python-owned SourceCatalog) or independently
proven from previously verified facts using an explicitly registered,
deterministic inference rule.

Scope boundary (Stage B2 only):
- Does NOT modify orchestration, API, SSE, governance, prompts, or AST allowlist.
- Does NOT implement B3 process isolation / worker pools (documented for B3).
"""

from collections.abc import Callable
from enum import Enum
import re
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
import sympy as sp

from app.verification.ir import (
    DAGValidationError,
    MAX_BRANCHES,
    EquivalenceClaim,
    EvaluateExpressionClaim,
    ExtractedTargetSpec,
    FiniteCompleteSolution,
    IncompleteSolution,
    MathRelation,
    ParameterizedSolution,
    PremiseNode,
    ProgressionClaim,
    ProposedAssumption,
    QuestionVerificationStatus,
    RelationOp,
    SolutionSet,
    SolveEquationClaim,
    TargetStatus,
    VerificationClaim,
    VerificationIR,
    VerifiedAssignmentFact,
    VerifiedClassificationFact,
    VerifiedDomainConditionFact,
    VerifiedExpressionValueFact,
    VerifiedFact,
    VerifiedRelationFact,
    validate_verification_dag,
)
from app.verification.source_catalog import SourceCatalog
from app.verification.sympy_verifier import (
    UnsafeExpressionError,
    _collect_ast_divisors,
    _is_allowed_symbol,
    _is_nonzero_expr,
    _normalize_progression_label,
    safe_parse_expression,
)


# ---------------------------------------------------------------------------
# Stage B2 typed result contracts
# ---------------------------------------------------------------------------


class GroundingStatus(str, Enum):
    EXACT = "exact"
    EQUIVALENT = "equivalent"
    UNSUPPORTED = "unsupported"
    UNVERIFIABLE = "unverifiable"
    UNCERTAIN_SOURCE = "uncertain_source"
    PLACEHOLDER_SOURCE = "placeholder_source"
    MISSING_SOURCE = "missing_source"
    CONTRADICTS_SOURCE = "contradicts_source"


class PremiseGroundingResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    premise_id: str
    source_id: str
    status: GroundingStatus
    reason: str
    emitted_fact: VerifiedRelationFact | None = None


class AssumptionClassification(str, Enum):
    GROUNDED = "grounded"
    IMPLIED = "implied"
    DOMAIN_CONDITION = "domain_condition"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class AssumptionProvenanceResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    assumption_id: str
    classification: AssumptionClassification
    reason: str
    emitted_fact: VerifiedDomainConditionFact | None = None


class InferenceOutcomeStatus(str, Enum):
    VERIFIED = "VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIABLE = "UNVERIFIABLE"
    UNSUPPORTED = "UNSUPPORTED"
    INVALID_DEPENDENCY = "INVALID_DEPENDENCY"


class InferenceClaimResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str
    status: InferenceOutcomeStatus
    applied_rule: str
    verified_dependencies: tuple[str, ...] = Field(default_factory=tuple)
    source_provenance: tuple[str, ...] = Field(default_factory=tuple)
    conditions_required: tuple[str, ...] = Field(default_factory=tuple)
    emitted_facts: tuple[VerifiedFact, ...] = Field(default_factory=tuple)
    reason: str


class TargetVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    target_status: TargetStatus
    target_expression: str | None = None
    computed_value: str | None = None
    solution: SolutionSet | None = None
    free_parameters: tuple[str, ...] = Field(default_factory=tuple)
    conditions_required: tuple[str, ...] = Field(default_factory=tuple)
    reason: str


class IRVerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    question_status: QuestionVerificationStatus
    dag_order: tuple[str, ...] = Field(default_factory=tuple)
    premise_results: tuple[PremiseGroundingResult, ...] = Field(default_factory=tuple)
    assumption_results: tuple[AssumptionProvenanceResult, ...] = Field(default_factory=tuple)
    claim_results: tuple[InferenceClaimResult, ...] = Field(default_factory=tuple)
    target_result: TargetVerificationResult | None = None
    conditions_required: tuple[str, ...] = Field(default_factory=tuple)
    reason: str


# ---------------------------------------------------------------------------
# Verifier-owned VerifiedFact constructors (never called on raw LLM dicts)
# ---------------------------------------------------------------------------


def _next_fact_id(counter: list[int]) -> str:
    counter[0] += 1
    return f"f_{counter[0]}"


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _split_relation_text(raw: str) -> MathRelation | None:
    """Parse a single relation string into MathRelation without guessing prose."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    for op_str, op_enum in (
        ("<=", RelationOp.LE),
        (">=", RelationOp.GE),
        ("!=", RelationOp.NEQ),
        ("=", RelationOp.EQ),
        ("<", RelationOp.LT),
        (">", RelationOp.GT),
    ):
        if op_str in cleaned:
            parts = cleaned.split(op_str)
            if len(parts) != 2:
                return None
            lhs, rhs = parts[0].strip(), parts[1].strip()
            if not lhs or not rhs:
                return None
            return MathRelation(lhs=lhs, op=op_enum, rhs=rhs)
    return None


def _expr_pair_equal(a: sp.Expr, b: sp.Expr, tol: float = 1e-6) -> bool | None:
    try:
        diff = sp.simplify(a - b)
        if diff == 0:
            return True
        if not diff.free_symbols:
            val = complex(diff.evalf())
            return abs(val.imag) <= tol and abs(val.real) <= tol
        return False
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Conservative source grounding
# ---------------------------------------------------------------------------


def ground_premise(
    premise: PremiseNode,
    catalog: SourceCatalog,
    *,
    run_id: str,
    fact_counter: list[int],
) -> PremiseGroundingResult:
    """Ground a PremiseNode against the Python-owned SourceCatalog conservatively."""
    span = catalog.get(premise.source_id)
    if span is None:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.MISSING_SOURCE,
            reason=f"Source ID '{premise.source_id}' does not exist in SourceCatalog.",
        )
    if span.is_placeholder:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.PLACEHOLDER_SOURCE,
            reason="Placeholder source span cannot establish a mathematical premise.",
        )
    if span.is_uncertain:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.UNCERTAIN_SOURCE,
            reason="Uncertain source span cannot establish a grounded premise.",
        )

    # Parse proposed premise relation via strict AST allowlist.
    try:
        p_lhs, _ = safe_parse_expression(premise.relation.lhs)
        p_rhs, _ = safe_parse_expression(premise.relation.rhs)
    except UnsafeExpressionError as exc:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.UNSUPPORTED,
            reason=f"Premise expression rejected by safe parser: {exc}",
        )

    src_rel = _split_relation_text(span.text)
    if src_rel is None:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.UNVERIFIABLE,
            reason=(
                "Source span is not a deterministically parseable relation; "
                "natural-language interpretation cannot be trusted as grounded."
            ),
        )

    try:
        s_lhs, _ = safe_parse_expression(src_rel.lhs)
        s_rhs, _ = safe_parse_expression(src_rel.rhs)
    except UnsafeExpressionError as exc:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.UNVERIFIABLE,
            reason=f"Source span could not be parsed safely: {exc}",
        )

    if src_rel.op != premise.relation.op:
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.CONTRADICTS_SOURCE,
            reason=(
                f"Relation operator '{premise.relation.op.value}' does not match "
                f"source operator '{src_rel.op.value}'."
            ),
        )

    exact_text = (
        _normalize_ws(premise.relation.lhs) == _normalize_ws(src_rel.lhs)
        and _normalize_ws(premise.relation.rhs) == _normalize_ws(src_rel.rhs)
    )
    if exact_text:
        fact = VerifiedRelationFact(
            fact_id=_next_fact_id(fact_counter),
            run_id=run_id,
            derived_from=(premise.source_id, premise.premise_id),
            relation=premise.relation,
            origin="grounded_premise",
        )
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.EXACT,
            reason="Premise matches source relation exactly.",
            emitted_fact=fact,
        )

    p_diff = sp.simplify(p_lhs - p_rhs)
    s_diff = sp.simplify(s_lhs - s_rhs)
    same_side = _expr_pair_equal(p_diff, s_diff)
    flipped_side = (
        _expr_pair_equal(p_diff, -s_diff)
        if premise.relation.op in (RelationOp.EQ, RelationOp.NEQ)
        else False
    )
    if same_side is True or flipped_side is True:
        fact = VerifiedRelationFact(
            fact_id=_next_fact_id(fact_counter),
            run_id=run_id,
            derived_from=(premise.source_id, premise.premise_id),
            relation=premise.relation,
            origin="grounded_premise",
        )
        return PremiseGroundingResult(
            premise_id=premise.premise_id,
            source_id=premise.source_id,
            status=GroundingStatus.EQUIVALENT,
            reason="Premise is AST-equivalent to source relation.",
            emitted_fact=fact,
        )

    return PremiseGroundingResult(
        premise_id=premise.premise_id,
        source_id=premise.source_id,
        status=GroundingStatus.CONTRADICTS_SOURCE,
        reason="Premise relation does not match or follow from referenced source span.",
    )


# ---------------------------------------------------------------------------
# Verifier-owned assumption provenance classification
# ---------------------------------------------------------------------------


def _canonical_span_supports_assumption(span_text: str, assumption: ProposedAssumption) -> bool:
    """Narrow deterministic rule matcher for explicitly stated domain assumptions."""
    text = _normalize_ws(span_text)
    sym = (assumption.symbol or "").strip()
    if not sym or not _is_allowed_symbol(sym):
        return False
    esc = re.escape(sym)

    kind = assumption.kind.value
    if kind == "positive":
        if re.search(rf"\b{esc}\s*>\s*0\b", text):
            return True
        if re.search(rf"\bpositive\b[^.;]*\b{esc}\b", text):
            return True
        if re.search(rf"\b{esc}\b[^.;]*\bis\s+positive\b", text):
            return True
        return False
    if kind == "nonzero":
        if re.search(rf"\b{esc}\s*!=\s*0\b", text):
            return True
        if re.search(rf"\bnon[-\s]?zero\b[^.;]*\b{esc}\b", text):
            return True
        if re.search(rf"\b{esc}\b[^.;]*\bis\s+non[-\s]?zero\b", text):
            return True
        return False
    if kind == "nonnegative":
        return bool(
            re.search(rf"\b{esc}\s*>=\s*0\b", text)
            or re.search(rf"\bnon[-\s]?negative\b[^.;]*\b{esc}\b", text)
        )
    if kind == "negative":
        return bool(
            re.search(rf"\b{esc}\s*<\s*0\b", text)
            or re.search(rf"\bnegative\b[^.;]*\b{esc}\b", text)
        )
    if kind == "integer":
        return bool(re.search(rf"\b{esc}\b[^.;]*\binteger\b|\binteger\b[^.;]*\b{esc}\b", text))
    if kind == "real":
        return bool(re.search(rf"\b{esc}\b[^.;]*\breal\b|\breal\b[^.;]*\b{esc}\b", text))
    return False


def _collect_grounded_divisors(grounded_facts: list[VerifiedRelationFact]) -> list[sp.Expr]:
    divisors: list[sp.Expr] = []
    for fact in grounded_facts:
        for raw in (fact.relation.lhs, fact.relation.rhs):
            try:
                divisors.extend(_collect_ast_divisors(raw))
            except Exception:
                continue
    return divisors


def _extract_constant_assignments(rel_facts: list[VerifiedRelationFact]) -> dict[str, sp.Expr]:
    const_map: dict[str, sp.Expr] = {}
    for fact in rel_facts:
        if fact.relation.op != RelationOp.EQ:
            continue
        try:
            lhs, _ = safe_parse_expression(fact.relation.lhs)
            rhs, _ = safe_parse_expression(fact.relation.rhs)
        except UnsafeExpressionError:
            continue
        if isinstance(lhs, sp.Symbol) and not rhs.free_symbols:
            const_map[lhs.name] = rhs
        elif isinstance(rhs, sp.Symbol) and not lhs.free_symbols:
            const_map[rhs.name] = lhs
    return const_map


def classify_assumption(
    assumption: ProposedAssumption,
    catalog: SourceCatalog,
    grounded_facts: list[VerifiedRelationFact],
    *,
    run_id: str,
    fact_counter: list[int],
) -> AssumptionProvenanceResult:
    """Assign verifier-owned provenance to a ProposedAssumption (never trusts LLM)."""
    sym = (assumption.symbol or "").strip() or None
    expr_str = (assumption.expression or "").strip() or None
    cond_val = assumption.kind.value
    supported_domain_conds = {
        "positive", "nonnegative", "negative", "nonzero", "integer", "real"
    }

    # Check direct contradiction against grounded constant assignments first.
    const_map = _extract_constant_assignments(grounded_facts)
    if sym and sym in const_map:
        val_c = complex(const_map[sym].evalf())
        if abs(val_c.imag) <= 1e-12:
            if cond_val == "nonzero" and abs(val_c.real) <= 1e-12:
                return AssumptionProvenanceResult(
                    assumption_id=assumption.assumption_id,
                    classification=AssumptionClassification.CONTRADICTED,
                    reason=f"Grounded fact fixes {sym} = 0, contradicting nonzero.",
                )
            if cond_val == "positive" and val_c.real <= 0:
                return AssumptionProvenanceResult(
                    assumption_id=assumption.assumption_id,
                    classification=AssumptionClassification.CONTRADICTED,
                    reason=f"Grounded fact fixes {sym} = {val_c.real}, contradicting positive.",
                )
            if cond_val == "negative" and val_c.real >= 0:
                return AssumptionProvenanceResult(
                    assumption_id=assumption.assumption_id,
                    classification=AssumptionClassification.CONTRADICTED,
                    reason=f"Grounded fact fixes {sym} = {val_c.real}, contradicting negative.",
                )
            if cond_val in supported_domain_conds:
                implied_ok = (
                    (cond_val == "nonzero" and abs(val_c.real) > 1e-12)
                    or (cond_val == "positive" and val_c.real > 0)
                    or (cond_val == "nonnegative" and val_c.real >= 0)
                    or (cond_val == "negative" and val_c.real < 0)
                )
                if implied_ok:
                    fact = VerifiedDomainConditionFact(
                        fact_id=_next_fact_id(fact_counter),
                        run_id=run_id,
                        derived_from=tuple(f.fact_id for f in grounded_facts if f.relation.op == RelationOp.EQ),
                        symbol=sym,
                        expression=expr_str,
                        condition=cond_val,  # type: ignore[arg-type]
                        established_by="well_definedness",
                    )
                    return AssumptionProvenanceResult(
                        assumption_id=assumption.assumption_id,
                        classification=AssumptionClassification.IMPLIED,
                        reason=f"Logically implied by grounded constant value for {sym}.",
                        emitted_fact=fact,
                    )

    # 1. Directly grounded in a non-uncertain, non-placeholder source span.
    if assumption.source_id is not None:
        span = catalog.get(assumption.source_id)
        if span and not span.is_placeholder and not span.is_uncertain:
            if (
                cond_val in supported_domain_conds
                and _canonical_span_supports_assumption(span.text, assumption)
            ):
                fact = VerifiedDomainConditionFact(
                    fact_id=_next_fact_id(fact_counter),
                    run_id=run_id,
                    derived_from=(assumption.source_id,),
                    symbol=sym,
                    expression=expr_str,
                    condition=cond_val,  # type: ignore[arg-type]
                    established_by="extracted_source",
                )
                return AssumptionProvenanceResult(
                    assumption_id=assumption.assumption_id,
                    classification=AssumptionClassification.GROUNDED,
                    reason="Assumption matches explicit canonical text in grounded source span.",
                    emitted_fact=fact,
                )

    # 2. Required well-definedness condition from a grounded premise denominator.
    if cond_val == "nonzero" and (sym or expr_str):
        target_raw = expr_str or sym or ""
        try:
            target_expr, _ = safe_parse_expression(target_raw)
        except UnsafeExpressionError:
            target_expr = None
        if target_expr is not None:
            for div in _collect_grounded_divisors(grounded_facts):
                if _expr_pair_equal(sp.simplify(div), sp.simplify(target_expr)) is True:
                    fact = VerifiedDomainConditionFact(
                        fact_id=_next_fact_id(fact_counter),
                        run_id=run_id,
                        derived_from=tuple(f.fact_id for f in grounded_facts),
                        symbol=sym,
                        expression=expr_str,
                        condition="nonzero",
                        established_by="well_definedness",
                    )
                    return AssumptionProvenanceResult(
                        assumption_id=assumption.assumption_id,
                        classification=AssumptionClassification.DOMAIN_CONDITION,
                        reason="Required nonzero denominator condition from grounded premise.",
                        emitted_fact=fact,
                    )

    return AssumptionProvenanceResult(
        assumption_id=assumption.assumption_id,
        classification=AssumptionClassification.UNSUPPORTED,
        reason=(
            f"Assumption '{cond_val}' for '{sym or expr_str or 'unknown'}' has no "
            "deterministic grounding or logical proof."
        ),
    )


# ---------------------------------------------------------------------------
# Explicit deterministic inference rule registry
# ---------------------------------------------------------------------------


def _build_domain_context(
    domain_facts: list[VerifiedDomainConditionFact],
) -> tuple[set[str], list[sp.Expr]]:
    pos_syms: set[str] = set()
    nonzero_exprs: list[sp.Expr] = []
    for df in domain_facts:
        if df.symbol and df.condition in ("positive", "negative"):
            pos_syms.add(df.symbol)
            if df.condition == "negative":
                nonzero_exprs.append(sp.Symbol(df.symbol))
        elif df.symbol and df.condition == "nonzero":
            nonzero_exprs.append(sp.Symbol(df.symbol))
        elif df.expression and df.condition == "nonzero":
            try:
                e, _ = safe_parse_expression(df.expression)
                nonzero_exprs.append(e)
            except UnsafeExpressionError:
                continue
    return pos_syms, nonzero_exprs


def _check_raw_divisors_safe(
    raw_exprs: list[str],
    pos_syms: set[str],
    nonzero_exprs: list[sp.Expr],
) -> tuple[bool, list[str]]:
    missing: list[str] = []
    for raw in raw_exprs:
        try:
            divs = _collect_ast_divisors(raw)
        except Exception:
            return False, [raw]
        for d in divs:
            nz = _is_nonzero_expr(d, pos_syms, nonzero_exprs)
            if nz is not True:
                missing.append(f"{sp.simplify(d)} != 0")
    return len(missing) == 0, missing


def _equations_from_facts(dep_facts: list[VerifiedFact]) -> tuple[list[sp.Eq], dict[str, sp.Symbol]]:
    eqs: list[sp.Eq] = []
    all_syms: dict[str, sp.Symbol] = {}
    for fact in dep_facts:
        if isinstance(fact, VerifiedRelationFact) and fact.relation.op == RelationOp.EQ:
            lhs, ls = safe_parse_expression(fact.relation.lhs)
            rhs, rs = safe_parse_expression(fact.relation.rhs)
            all_syms.update(ls)
            all_syms.update(rs)
            eqs.append(sp.Eq(lhs, rhs))
        elif isinstance(fact, VerifiedAssignmentFact):
            if isinstance(fact.solution, FiniteCompleteSolution) and len(fact.solution.branches) == 1:
                for k, v in fact.solution.branches[0].items():
                    ks = sp.Symbol(k)
                    ve, vs = safe_parse_expression(v)
                    all_syms[k] = ks
                    all_syms.update(vs)
                    eqs.append(sp.Eq(ks, ve))
    return eqs, all_syms


def _rule_equivalence(
    claim: EquivalenceClaim,
    dep_facts: list[VerifiedFact],
    domain_facts: list[VerifiedDomainConditionFact],
    run_id: str,
    fact_counter: list[int],
    source_prov: tuple[str, ...],
) -> InferenceClaimResult:
    pos_syms, nonzero_exprs = _build_domain_context(domain_facts)
    div_ok, missing = _check_raw_divisors_safe(
        [claim.lhs_expression, claim.rhs_expression], pos_syms, nonzero_exprs
    )
    if not div_ok:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="equivalence",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            conditions_required=tuple(missing),
            reason="Cannot cancel or divide by expression without proven nonzero condition.",
        )

    try:
        lhs, _ = safe_parse_expression(claim.lhs_expression)
        rhs, _ = safe_parse_expression(claim.rhs_expression)
        eqs, all_syms = _equations_from_facts(dep_facts)
    except UnsafeExpressionError as exc:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNSUPPORTED,
            applied_rule="equivalence",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=str(exc),
        )

    direct = _expr_pair_equal(lhs, rhs)
    if direct is True:
        fact = VerifiedRelationFact(
            fact_id=_next_fact_id(fact_counter),
            run_id=run_id,
            derived_from=tuple(claim.depends_on),
            relation=MathRelation(lhs=claim.lhs_expression, op=RelationOp.EQ, rhs=claim.rhs_expression),
            origin="inferred",
        )
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.VERIFIED,
            applied_rule="equivalence",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            emitted_facts=(fact,),
            reason="LHS and RHS are deterministically equivalent.",
        )

    if eqs:
        try:
            sols = sp.solve(eqs, list(all_syms.values()), dict=True)
        except Exception:
            sols = []
        if sols and len(sols) <= MAX_BRANCHES:
            checks = [_expr_pair_equal(lhs.subs(s), rhs.subs(s)) for s in sols]
            if all(c is True for c in checks):
                fact = VerifiedRelationFact(
                    fact_id=_next_fact_id(fact_counter),
                    run_id=run_id,
                    derived_from=tuple(claim.depends_on),
                    relation=MathRelation(
                        lhs=claim.lhs_expression, op=RelationOp.EQ, rhs=claim.rhs_expression
                    ),
                    origin="inferred",
                )
                return InferenceClaimResult(
                    claim_id=claim.claim_id,
                    status=InferenceOutcomeStatus.VERIFIED,
                    applied_rule="equivalence",
                    verified_dependencies=tuple(claim.depends_on),
                    source_provenance=source_prov,
                    emitted_facts=(fact,),
                    reason="LHS and RHS are equivalent under verified dependencies.",
                )
            if all(c is False for c in checks):
                return InferenceClaimResult(
                    claim_id=claim.claim_id,
                    status=InferenceOutcomeStatus.CONTRADICTED,
                    applied_rule="equivalence",
                    verified_dependencies=tuple(claim.depends_on),
                    source_provenance=source_prov,
                    reason="LHS and RHS are deterministically unequal under verified dependencies.",
                )

    if direct is False and not (lhs - rhs).free_symbols:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.CONTRADICTED,
            applied_rule="equivalence",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason="Constant expressions are unequal.",
        )

    return InferenceClaimResult(
        claim_id=claim.claim_id,
        status=InferenceOutcomeStatus.UNVERIFIABLE,
        applied_rule="equivalence",
        verified_dependencies=tuple(claim.depends_on),
        source_provenance=source_prov,
        reason="Could not establish equivalence deterministically within supported fragment.",
    )


def _rule_solve_equation(
    claim: SolveEquationClaim,
    dep_facts: list[VerifiedFact],
    domain_facts: list[VerifiedDomainConditionFact],
    run_id: str,
    fact_counter: list[int],
    source_prov: tuple[str, ...],
) -> InferenceClaimResult:
    try:
        eqs, all_syms = _equations_from_facts(dep_facts)
        target_syms = [sp.Symbol(u) for u in claim.unknowns]
        proposed_map = {
            u: safe_parse_expression(v)[0] for u, v in claim.proposed_solution.items()
        }
    except UnsafeExpressionError as exc:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNSUPPORTED,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=str(exc),
        )

    if not eqs:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason="No verified equality dependencies available to solve.",
        )

    # First check whether proposed_solution satisfies every equation directly.
    sub_dict = {sp.Symbol(k): v for k, v in proposed_map.items()}
    sat_checks = [
        _expr_pair_equal(eq.lhs.subs(sub_dict), eq.rhs.subs(sub_dict)) for eq in eqs
    ]
    if any(c is False for c in sat_checks):
        # Only report CONTRADICTED when no free symbols remain after substitution.
        has_free = any((eq.lhs.subs(sub_dict) - eq.rhs.subs(sub_dict)).free_symbols for eq in eqs)
        if not has_free:
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.CONTRADICTED,
                applied_rule="solve_equation",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                reason="Proposed solution fails one or more verified equations.",
            )

    try:
        sols = sp.solve(eqs, target_syms or list(all_syms.values()), dict=True)
    except Exception:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason="Equation system is outside the supported solvable fragment.",
        )

    if not sols:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason="No symbolic solution found within supported fragment.",
        )

    if len(sols) > MAX_BRANCHES:
        inc_fact = VerifiedAssignmentFact(
            fact_id=_next_fact_id(fact_counter),
            run_id=run_id,
            derived_from=tuple(claim.depends_on),
            solution=IncompleteSolution(reason="branch_limit_exceeded"),
        )
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            emitted_facts=(inc_fact,),
            reason="Solution count exceeds MAX_BRANCHES; completeness cannot be certified.",
        )

    # Detect parameterized (infinite) solution family.
    bound_keys = {k.name for s in sols for k in s.keys()}
    free_params = sorted(
        {
            fs.name
            for s in sols
            for expr in s.values()
            for fs in expr.free_symbols
            if fs.name not in bound_keys
        }
    )
    if free_params:
        bindings = {k.name: str(sp.simplify(v)) for k, v in sols[0].items()}
        param_fact = VerifiedAssignmentFact(
            fact_id=_next_fact_id(fact_counter),
            run_id=run_id,
            derived_from=tuple(claim.depends_on),
            solution=ParameterizedSolution(
                free_parameters=free_params, bindings=bindings
            ),
        )
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            emitted_facts=(param_fact,),
            reason=f"Underdetermined system with free parameter(s): {', '.join(free_params)}.",
        )

    branches = [
        {k.name: str(sp.simplify(v)) for k, v in s.items()} for s in sols
    ]
    fin_fact = VerifiedAssignmentFact(
        fact_id=_next_fact_id(fact_counter),
        run_id=run_id,
        derived_from=tuple(claim.depends_on),
        solution=FiniteCompleteSolution(branches=branches),
    )

    if claim.require_unique and len(sols) > 1:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            emitted_facts=(fin_fact,),
            reason="Multiple solution branches exist; uniqueness required.",
        )

    matched_branch = any(
        all(
            sp.Symbol(k) in s and _expr_pair_equal(s[sp.Symbol(k)], v) is True
            for k, v in proposed_map.items()
        )
        for s in sols
    )
    if matched_branch:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.VERIFIED,
            applied_rule="solve_equation",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            emitted_facts=(fin_fact,),
            reason="Proposed solution verified against all equations and branches.",
        )

    return InferenceClaimResult(
        claim_id=claim.claim_id,
        status=InferenceOutcomeStatus.CONTRADICTED,
        applied_rule="solve_equation",
        verified_dependencies=tuple(claim.depends_on),
        source_provenance=source_prov,
        emitted_facts=(fin_fact,),
        reason="Proposed solution does not match any verified solution branch.",
    )


def _rule_evaluate_expression(
    claim: EvaluateExpressionClaim,
    dep_facts: list[VerifiedFact],
    domain_facts: list[VerifiedDomainConditionFact],
    run_id: str,
    fact_counter: list[int],
    source_prov: tuple[str, ...],
) -> InferenceClaimResult:
    pos_syms, nonzero_exprs = _build_domain_context(domain_facts)
    div_ok, missing = _check_raw_divisors_safe(
        [claim.target_expression], pos_syms, nonzero_exprs
    )
    if not div_ok:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="evaluate_expression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            conditions_required=tuple(missing),
            reason="Target expression contains a division without proven nonzero denominator.",
        )

    try:
        target_expr, _ = safe_parse_expression(claim.target_expression)
        prop_expr, _ = safe_parse_expression(claim.proposed_value)
        eqs, all_syms = _equations_from_facts(dep_facts)
    except UnsafeExpressionError as exc:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNSUPPORTED,
            applied_rule="evaluate_expression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=str(exc),
        )

    if eqs:
        try:
            sols = sp.solve(eqs, list(all_syms.values()), dict=True)
        except Exception:
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.UNVERIFIABLE,
                applied_rule="evaluate_expression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                reason="Could not solve verified dependencies to evaluate target.",
            )
        if not sols:
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.UNVERIFIABLE,
                applied_rule="evaluate_expression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                reason="No solution found for verified dependencies.",
            )
        if len(sols) > MAX_BRANCHES:
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.UNVERIFIABLE,
                applied_rule="evaluate_expression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                reason="Branch limit exceeded while evaluating target.",
            )
        evals = [sp.simplify(target_expr.subs(s)) for s in sols]
    else:
        evals = [sp.simplify(target_expr)]

    # Check for unresolved free parameters not present in proposed value.
    unresolved = sorted(
        {
            fs.name
            for ev in evals
            for fs in (ev.free_symbols - prop_expr.free_symbols)
        }
    )
    if unresolved:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="evaluate_expression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=(
                "Target remains parameterized over free symbol(s): "
                f"{', '.join(unresolved)} (evaluated={evals[0]})."
            ),
        )

    matches = [_expr_pair_equal(ev, prop_expr) for ev in evals]
    if all(m is True for m in matches):
        fact = VerifiedExpressionValueFact(
            fact_id=_next_fact_id(fact_counter),
            run_id=run_id,
            derived_from=tuple(claim.depends_on),
            expression=claim.target_expression,
            value=str(evals[0]),
            holds_over="unique_solution" if len(evals) == 1 else "all_solutions",
        )
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.VERIFIED,
            applied_rule="evaluate_expression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            emitted_facts=(fact,),
            reason="Target expression matches proposed value across all valid solutions.",
        )

    if all(m is False for m in matches):
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.CONTRADICTED,
            applied_rule="evaluate_expression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=f"Target evaluates to '{evals[0]}', contradicting proposed '{claim.proposed_value}'.",
        )

    return InferenceClaimResult(
        claim_id=claim.claim_id,
        status=InferenceOutcomeStatus.UNVERIFIABLE,
        applied_rule="evaluate_expression",
        verified_dependencies=tuple(claim.depends_on),
        source_provenance=source_prov,
        reason="Target yields conflicting values across solution branches.",
    )


def _rule_progression(
    claim: ProgressionClaim,
    dep_facts: list[VerifiedFact],
    domain_facts: list[VerifiedDomainConditionFact],
    run_id: str,
    fact_counter: list[int],
    source_prov: tuple[str, ...],
) -> InferenceClaimResult:
    """Classify AP (no positivity needed), GP (nonzero needed), or HP (nonzero needed)."""
    pos_syms, nonzero_exprs = _build_domain_context(domain_facts)
    div_ok, missing = _check_raw_divisors_safe(
        list(claim.sequence_terms), pos_syms, nonzero_exprs
    )
    if not div_ok:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNVERIFIABLE,
            applied_rule="progression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            conditions_required=tuple(missing),
            reason="Sequence term denominator is not proven nonzero.",
        )

    try:
        orig_terms = [safe_parse_expression(t)[0] for t in claim.sequence_terms]
        eqs, all_syms = _equations_from_facts(dep_facts)
    except UnsafeExpressionError as exc:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.UNSUPPORTED,
            applied_rule="progression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=str(exc),
        )

    sub_sol: dict[sp.Symbol, sp.Expr] = {}
    if eqs:
        sols = sp.solve(eqs, list(all_syms.values()), dict=True)
        if not sols:
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.UNVERIFIABLE,
                applied_rule="progression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                reason="Could not solve verified constraints for progression check.",
            )
        sub_sol = sols[0]

    eval_terms = [sp.simplify(t.subs(sub_sol)) if sub_sol else sp.simplify(t) for t in orig_terms]
    diffs = [sp.simplify(eval_terms[i + 1] - eval_terms[i]) for i in range(len(eval_terms) - 1)]
    is_ap = all(sp.simplify(d - diffs[0]) == 0 for d in diffs[1:])

    all_terms_nz = all(
        _is_nonzero_expr(ot, pos_syms, nonzero_exprs) is True
        or _is_nonzero_expr(et, pos_syms, nonzero_exprs) is True
        for ot, et in zip(orig_terms, eval_terms, strict=True)
    )
    is_gp: bool | None = None
    is_hp: bool | None = None
    if all_terms_nz:
        ratios = [sp.simplify(eval_terms[i + 1] / eval_terms[i]) for i in range(len(eval_terms) - 1)]
        is_gp = all(sp.simplify(r - ratios[0]) == 0 for r in ratios[1:])
        recips = [sp.simplify(1 / t) for t in eval_terms]
        rdiffs = [sp.simplify(recips[i + 1] - recips[i]) for i in range(len(recips) - 1)]
        is_hp = all(sp.simplify(d - rdiffs[0]) == 0 for d in rdiffs[1:])

    claimed = _normalize_progression_label(claim.proposed_classification)
    if claimed == "ap":
        if is_ap:
            fact = VerifiedClassificationFact(
                fact_id=_next_fact_id(fact_counter),
                run_id=run_id,
                derived_from=tuple(claim.depends_on),
                terms=tuple(claim.sequence_terms),
                classification="ap",
            )
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.VERIFIED,
                applied_rule="progression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                emitted_facts=(fact,),
                reason="Consecutive differences are equal (no positivity required for AP).",
            )
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.CONTRADICTED,
            applied_rule="progression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason="Consecutive differences are not equal; sequence is not an AP.",
        )

    if claimed in ("gp", "hp"):
        prop_val = is_gp if claimed == "gp" else is_hp
        if prop_val is None:
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.UNVERIFIABLE,
                applied_rule="progression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                conditions_required=("nonzero sequence terms",),
                reason=f"Cannot verify {claimed.upper()} without proven nonzero terms.",
            )
        if prop_val is True:
            fact = VerifiedClassificationFact(
                fact_id=_next_fact_id(fact_counter),
                run_id=run_id,
                derived_from=tuple(claim.depends_on),
                terms=tuple(claim.sequence_terms),
                classification=claimed,  # type: ignore[arg-type]
            )
            return InferenceClaimResult(
                claim_id=claim.claim_id,
                status=InferenceOutcomeStatus.VERIFIED,
                applied_rule="progression",
                verified_dependencies=tuple(claim.depends_on),
                source_provenance=source_prov,
                emitted_facts=(fact,),
                reason=f"Sequence satisfies {claimed.upper()} property with nonzero terms.",
            )
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.CONTRADICTED,
            applied_rule="progression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason=f"Sequence does not satisfy {claimed.upper()} property.",
        )

    if is_ap or is_gp is True or is_hp is True:
        return InferenceClaimResult(
            claim_id=claim.claim_id,
            status=InferenceOutcomeStatus.CONTRADICTED,
            applied_rule="progression",
            verified_dependencies=tuple(claim.depends_on),
            source_provenance=source_prov,
            reason="Claim 'none' is contradicted because sequence is a valid progression.",
        )
    return InferenceClaimResult(
        claim_id=claim.claim_id,
        status=InferenceOutcomeStatus.UNVERIFIABLE,
        applied_rule="progression",
        verified_dependencies=tuple(claim.depends_on),
        source_provenance=source_prov,
        reason="Cannot exhaustively prove 'none' deterministically.",
    )


_RuleFn = Callable[
    [Any, list[VerifiedFact], list[VerifiedDomainConditionFact], str, list[int], tuple[str, ...]],
    InferenceClaimResult,
]

_INFERENCE_RULES: dict[str, _RuleFn] = {
    "equivalence": _rule_equivalence,
    "solve_equation": _rule_solve_equation,
    "evaluate_expression": _rule_evaluate_expression,
    "progression": _rule_progression,
}


# ---------------------------------------------------------------------------
# Bounded final-target verification foundation
# ---------------------------------------------------------------------------


def verify_target_against_facts(
    target_spec: ExtractedTargetSpec,
    final_claim: VerificationClaim,
    final_outcome: InferenceClaimResult,
) -> TargetVerificationResult:
    """Check whether final_outcome establishes the extraction-anchored target_spec."""
    if target_spec.target_expression and isinstance(final_claim, EvaluateExpressionClaim):
        try:
            spec_expr, _ = safe_parse_expression(target_spec.target_expression)
            claim_expr, _ = safe_parse_expression(final_claim.target_expression)
        except UnsafeExpressionError as exc:
            return TargetVerificationResult(
                target_status=TargetStatus.UNVERIFIABLE,
                target_expression=target_spec.target_expression,
                reason=f"Target expression rejected by safe parser: {exc}",
            )
        if _expr_pair_equal(spec_expr, claim_expr) is not True:
            return TargetVerificationResult(
                target_status=TargetStatus.UNVERIFIABLE,
                target_expression=target_spec.target_expression,
                reason=(
                    f"Final claim target '{final_claim.target_expression}' does not match "
                    f"extracted requested target '{target_spec.target_expression}'."
                ),
            )

    if final_outcome.status == InferenceOutcomeStatus.VERIFIED:
        computed: str | None = None
        sol_set: SolutionSet | None = None
        for fact in final_outcome.emitted_facts:
            if isinstance(fact, VerifiedExpressionValueFact):
                computed = fact.value
            elif isinstance(fact, VerifiedAssignmentFact):
                sol_set = fact.solution
            elif isinstance(fact, VerifiedClassificationFact):
                computed = fact.classification
        return TargetVerificationResult(
            target_status=TargetStatus.VERIFIED,
            target_expression=target_spec.target_expression,
            computed_value=computed,
            solution=sol_set,
            conditions_required=final_outcome.conditions_required,
            reason="Requested target is verified by grounded facts and deterministic inference.",
        )

    if final_outcome.status == InferenceOutcomeStatus.CONTRADICTED:
        return TargetVerificationResult(
            target_status=TargetStatus.INCORRECT,
            target_expression=target_spec.target_expression,
            reason=final_outcome.reason,
        )

    # Preserve parameterized solution/free params when present.
    sol_set = None
    free_params: tuple[str, ...] = ()
    for fact in final_outcome.emitted_facts:
        if isinstance(fact, VerifiedAssignmentFact):
            sol_set = fact.solution
            if isinstance(fact.solution, ParameterizedSolution):
                free_params = tuple(fact.solution.free_parameters)

    return TargetVerificationResult(
        target_status=TargetStatus.UNVERIFIABLE,
        target_expression=target_spec.target_expression,
        solution=sol_set,
        free_parameters=free_params,
        conditions_required=final_outcome.conditions_required,
        reason=final_outcome.reason,
    )


# ---------------------------------------------------------------------------
# Top-level Stage B2 IR verification entry point
# ---------------------------------------------------------------------------


def verify_ir(
    ir: VerificationIR,
    catalog: SourceCatalog,
    *,
    target_spec: ExtractedTargetSpec | None = None,
    run_id: str | None = None,
) -> IRVerificationReport:
    """Execute Stage B2 grounding, provenance, DAG, and deterministic inference."""
    rid = run_id or uuid4().hex
    fact_counter = [0]

    # 1. Structural DAG validation (separate from mathematical proof validity).
    try:
        dag = validate_verification_dag(ir)
    except DAGValidationError as exc:
        return IRVerificationReport(
            run_id=rid,
            question_status=QuestionVerificationStatus.UNVERIFIABLE,
            reason=f"DAG validation failed ({exc.code}): {exc}",
        )

    # 2. Conservative premise grounding against Python-owned SourceCatalog.
    premise_results: list[PremiseGroundingResult] = []
    verified_facts_by_node: dict[str, list[VerifiedFact]] = {}
    source_prov_by_node: dict[str, tuple[str, ...]] = {}
    grounded_rel_facts: list[VerifiedRelationFact] = []

    for premise in ir.premises:
        gr = ground_premise(premise, catalog, run_id=rid, fact_counter=fact_counter)
        premise_results.append(gr)
        if gr.emitted_fact is not None:
            verified_facts_by_node[premise.premise_id] = [gr.emitted_fact]
            source_prov_by_node[premise.premise_id] = (premise.source_id,)
            grounded_rel_facts.append(gr.emitted_fact)

    # 3. Verifier-owned assumption provenance classification.
    assumption_results: list[AssumptionProvenanceResult] = []
    assumption_by_id: dict[str, AssumptionProvenanceResult] = {}
    for assumption in ir.assumptions:
        ar = classify_assumption(
            assumption,
            catalog,
            grounded_rel_facts,
            run_id=rid,
            fact_counter=fact_counter,
        )
        assumption_results.append(ar)
        assumption_by_id[assumption.assumption_id] = ar

    # 4. Execute explicit inference rules in canonical topological order.
    claim_map = {c.claim_id: c for c in ir.claims}
    claim_results: list[InferenceClaimResult] = []
    claim_result_map: dict[str, InferenceClaimResult] = {}
    all_conditions: list[str] = []

    for cid in dag.topological_order:
        claim = claim_map[cid]

        # Check all dependencies resolved to verified facts.
        missing_or_invalid: list[str] = [
            dep for dep in claim.depends_on if dep not in verified_facts_by_node
        ]
        if missing_or_invalid:
            cr = InferenceClaimResult(
                claim_id=cid,
                status=InferenceOutcomeStatus.INVALID_DEPENDENCY,
                applied_rule=claim.kind,
                reason=f"Unverified or missing dependency: {', '.join(missing_or_invalid)}.",
            )
            claim_results.append(cr)
            claim_result_map[cid] = cr
            continue

        # Check all referenced assumptions are accepted by verifier.
        domain_facts: list[VerifiedDomainConditionFact] = []
        rejected_assumptions: list[str] = []
        for aid in claim.assumption_ids:
            ar = assumption_by_id[aid]
            if ar.emitted_fact is not None:
                domain_facts.append(ar.emitted_fact)
            else:
                rejected_assumptions.append(ar.reason)

        if rejected_assumptions:
            cr = InferenceClaimResult(
                claim_id=cid,
                status=InferenceOutcomeStatus.UNVERIFIABLE,
                applied_rule=claim.kind,
                verified_dependencies=tuple(claim.depends_on),
                conditions_required=tuple(rejected_assumptions),
                reason="Claim relies on unsupported or contradicted assumption(s).",
            )
            claim_results.append(cr)
            claim_result_map[cid] = cr
            all_conditions.extend(rejected_assumptions)
            continue

        rule_fn = _INFERENCE_RULES.get(claim.kind)
        if rule_fn is None:
            cr = InferenceClaimResult(
                claim_id=cid,
                status=InferenceOutcomeStatus.UNSUPPORTED,
                applied_rule=claim.kind,
                reason=f"Unsupported inference rule '{claim.kind}'.",
            )
            claim_results.append(cr)
            claim_result_map[cid] = cr
            continue

        dep_facts: list[VerifiedFact] = []
        prov_set: list[str] = []
        for dep in claim.depends_on:
            dep_facts.extend(verified_facts_by_node[dep])
            for sp_id in source_prov_by_node.get(dep, ()):
                if sp_id not in prov_set:
                    prov_set.append(sp_id)

        cr = rule_fn(claim, dep_facts, domain_facts, rid, fact_counter, tuple(prov_set))
        claim_results.append(cr)
        claim_result_map[cid] = cr
        all_conditions.extend(cr.conditions_required)
        if cr.status == InferenceOutcomeStatus.VERIFIED and cr.emitted_facts:
            verified_facts_by_node[cid] = list(cr.emitted_facts)
            source_prov_by_node[cid] = tuple(prov_set)

    # 5. Final-target verification (separate from intermediate claim failures).
    final_claim = claim_map[ir.final_claim_id]
    final_outcome = claim_result_map[ir.final_claim_id]
    target_res: TargetVerificationResult | None = None
    if target_spec is not None:
        target_res = verify_target_against_facts(target_spec, final_claim, final_outcome)
        if target_res.target_status == TargetStatus.VERIFIED:
            q_status = QuestionVerificationStatus.VERIFIED
        elif target_res.target_status == TargetStatus.INCORRECT:
            q_status = QuestionVerificationStatus.INCORRECT
        else:
            q_status = QuestionVerificationStatus.UNVERIFIABLE
        reason = target_res.reason
    else:
        if final_outcome.status == InferenceOutcomeStatus.VERIFIED:
            q_status = QuestionVerificationStatus.VERIFIED
        elif final_outcome.status == InferenceOutcomeStatus.CONTRADICTED:
            q_status = QuestionVerificationStatus.INCORRECT
        else:
            q_status = QuestionVerificationStatus.UNVERIFIABLE
        reason = final_outcome.reason

    return IRVerificationReport(
        run_id=rid,
        question_status=q_status,
        dag_order=dag.topological_order,
        premise_results=tuple(premise_results),
        assumption_results=tuple(assumption_results),
        claim_results=tuple(claim_results),
        target_result=target_res,
        conditions_required=tuple(dict.fromkeys(all_conditions)),
        reason=reason,
    )
