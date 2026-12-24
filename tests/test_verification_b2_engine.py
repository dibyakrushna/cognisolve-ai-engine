"""Stage B2 adversarial & unit tests: grounding, assumptions, inference, and targets."""

from app.extraction.schemas import ExtractedQuestion, MCQOption, QuestionType
from app.verification.ir import (
    EquivalenceClaim,
    EvaluateExpressionClaim,
    ExtractedTargetSpec,
    FiniteCompleteSolution,
    MathRelation,
    ParameterizedSolution,
    PremiseNode,
    ProgressionClaim,
    ProposedAssumption,
    QuestionVerificationStatus,
    RelationOp,
    SolveEquationClaim,
    TargetStatus,
    VerificationIR,
)
from app.verification.provenance import (
    AssumptionClassification,
    GroundingStatus,
    InferenceOutcomeStatus,
    classify_assumption,
    ground_premise,
    verify_ir,
)
from app.verification.source_catalog import build_source_catalog


def _catalog(
    text: str = "Find the value.",
    exprs: list[str] | None = None,
    mcq_options: list[MCQOption] | None = None,
    has_uncertainty: bool = False,
):
    ext = ExtractedQuestion(
        question_text=text,
        question_type=QuestionType.NUMERICAL,
        mathematical_expressions=exprs or [],
        mcq_options=mcq_options or [],
        has_uncertainty=has_uncertainty,
    )
    return ext, build_source_catalog(ext)


# ---------------------------------------------------------------------------
# Grounding tests
# ---------------------------------------------------------------------------


def test_grounding_exact_and_ast_equivalent_accepted() -> None:
    _, cat = _catalog(exprs=["2*x + 3 = 11"])
    p_exact = PremiseNode(
        premise_id="p_1",
        relation=MathRelation(lhs="2*x + 3", op=RelationOp.EQ, rhs="11"),
        source_id="src_expr_0",
    )
    r_exact = ground_premise(p_exact, cat, run_id="r1", fact_counter=[0])
    assert r_exact.status == GroundingStatus.EXACT
    assert r_exact.emitted_fact is not None
    assert r_exact.emitted_fact.origin == "grounded_premise"

    p_equiv = PremiseNode(
        premise_id="p_2",
        relation=MathRelation(lhs="2*x", op=RelationOp.EQ, rhs="8"),
        source_id="src_expr_0",
    )
    r_equiv = ground_premise(p_equiv, cat, run_id="r1", fact_counter=[0])
    assert r_equiv.status == GroundingStatus.EQUIVALENT
    assert r_equiv.emitted_fact is not None


def test_grounding_rejects_fabricated_unrelated_paraphrase_placeholder_and_uncertain() -> None:
    _, cat = _catalog(
        text="The income grows by the same amount each year.",
        exprs=["2*x + 3 = 11"],
        mcq_options=[MCQOption(label="(a)", text="", is_uncertain=True)],
    )

    # Fabricated equation referencing valid source span
    p_fab = PremiseNode(
        premise_id="p_fab",
        relation=MathRelation(lhs="2*x + 3", op=RelationOp.EQ, rhs="13"),
        source_id="src_expr_0",
    )
    assert ground_premise(p_fab, cat, run_id="r1", fact_counter=[0]).status == (
        GroundingStatus.CONTRADICTS_SOURCE
    )

    # Valid source ID with completely unrelated equation
    p_unrel = PremiseNode(
        premise_id="p_unrel",
        relation=MathRelation(lhs="y", op=RelationOp.EQ, rhs="99"),
        source_id="src_expr_0",
    )
    assert ground_premise(p_unrel, cat, run_id="r1", fact_counter=[0]).status == (
        GroundingStatus.CONTRADICTS_SOURCE
    )

    # Natural-language prose paraphrase cannot establish a grounded premise
    p_prose = PremiseNode(
        premise_id="p_prose",
        relation=MathRelation(lhs="d", op=RelationOp.EQ, rhs="10000"),
        source_id="src_qt_0",
    )
    assert ground_premise(p_prose, cat, run_id="r1", fact_counter=[0]).status == (
        GroundingStatus.UNVERIFIABLE
    )

    # Placeholder empty MCQ option cannot establish a premise
    p_ph = PremiseNode(
        premise_id="p_ph",
        relation=MathRelation(lhs="x", op=RelationOp.EQ, rhs="1"),
        source_id="src_opt_a",
    )
    assert ground_premise(p_ph, cat, run_id="r1", fact_counter=[0]).status == (
        GroundingStatus.PLACEHOLDER_SOURCE
    )

    # Missing source ID rejected
    p_miss = PremiseNode(
        premise_id="p_miss",
        relation=MathRelation(lhs="x", op=RelationOp.EQ, rhs="1"),
        source_id="src_expr_9",
    )
    assert ground_premise(p_miss, cat, run_id="r1", fact_counter=[0]).status == (
        GroundingStatus.MISSING_SOURCE
    )

    # Uncertain extraction cannot ground a premise
    _, u_cat = _catalog(exprs=["2*x + 3 = 11"], has_uncertainty=True)
    p_unc = PremiseNode(
        premise_id="p_unc",
        relation=MathRelation(lhs="2*x + 3", op=RelationOp.EQ, rhs="11"),
        source_id="src_expr_0",
    )
    assert ground_premise(p_unc, u_cat, run_id="r1", fact_counter=[0]).status == (
        GroundingStatus.UNCERTAIN_SOURCE
    )


# ---------------------------------------------------------------------------
# Assumption provenance tests
# ---------------------------------------------------------------------------


def test_assumption_provenance_grounded_implied_domain_unsupported_contradicted() -> None:
    _, cat = _catalog(
        text="Let positive numbers a, b, c be in AP.",
        exprs=["1/q = 2", "z = 0", "k = 5"],
    )
    p_q = ground_premise(
        PremiseNode(
            premise_id="p_q",
            relation=MathRelation(lhs="1/q", op=RelationOp.EQ, rhs="2"),
            source_id="src_expr_0",
        ),
        cat,
        run_id="r1",
        fact_counter=[0],
    )
    p_z = ground_premise(
        PremiseNode(
            premise_id="p_z",
            relation=MathRelation(lhs="z", op=RelationOp.EQ, rhs="0"),
            source_id="src_expr_1",
        ),
        cat,
        run_id="r1",
        fact_counter=[1],
    )
    p_k = ground_premise(
        PremiseNode(
            premise_id="p_k",
            relation=MathRelation(lhs="k", op=RelationOp.EQ, rhs="5"),
            source_id="src_expr_2",
        ),
        cat,
        run_id="r1",
        fact_counter=[2],
    )
    grounded = [p_q.emitted_fact, p_z.emitted_fact, p_k.emitted_fact]
    assert all(f is not None for f in grounded)

    # 1. Grounded canonical source assumption -> GROUNDED
    a_pos = classify_assumption(
        ProposedAssumption(assumption_id="a_1", kind="positive", symbol="a", source_id="src_qt_0"),
        cat,
        grounded,  # type: ignore[arg-type]
        run_id="r1",
        fact_counter=[10],
    )
    assert a_pos.classification == AssumptionClassification.GROUNDED
    assert a_pos.emitted_fact is not None
    assert a_pos.emitted_fact.established_by == "extracted_source"

    # 2. Logically implied by grounded constant k = 5 -> IMPLIED
    a_imp = classify_assumption(
        ProposedAssumption(assumption_id="a_2", kind="positive", symbol="k"),
        cat,
        grounded,  # type: ignore[arg-type]
        run_id="r1",
        fact_counter=[11],
    )
    assert a_imp.classification == AssumptionClassification.IMPLIED

    # 3. Required denominator condition from grounded premise 1/q = 2 -> DOMAIN_CONDITION
    a_dom = classify_assumption(
        ProposedAssumption(assumption_id="a_3", kind="nonzero", symbol="q"),
        cat,
        grounded,  # type: ignore[arg-type]
        run_id="r1",
        fact_counter=[12],
    )
    assert a_dom.classification == AssumptionClassification.DOMAIN_CONDITION

    # 4. Unsupported positivity / nonzero assumption -> UNSUPPORTED
    a_unsup_pos = classify_assumption(
        ProposedAssumption(assumption_id="a_4", kind="positive", symbol="x"),
        cat,
        grounded,  # type: ignore[arg-type]
        run_id="r1",
        fact_counter=[13],
    )
    assert a_unsup_pos.classification == AssumptionClassification.UNSUPPORTED
    assert a_unsup_pos.emitted_fact is None

    a_unsup_nz = classify_assumption(
        ProposedAssumption(assumption_id="a_5", kind="nonzero", symbol="y"),
        cat,
        grounded,  # type: ignore[arg-type]
        run_id="r1",
        fact_counter=[14],
    )
    assert a_unsup_nz.classification == AssumptionClassification.UNSUPPORTED

    # 5. Contradicted assumption (z = 0 vs nonzero) -> CONTRADICTED
    a_contra = classify_assumption(
        ProposedAssumption(assumption_id="a_6", kind="nonzero", symbol="z"),
        cat,
        grounded,  # type: ignore[arg-type]
        run_id="r1",
        fact_counter=[15],
    )
    assert a_contra.classification == AssumptionClassification.CONTRADICTED


# ---------------------------------------------------------------------------
# Inference engine & DAG separation tests
# ---------------------------------------------------------------------------


def test_valid_multistep_derivation_and_deterministic_serialization() -> None:
    ext, cat = _catalog(exprs=["6*a + 69*d = 225"])
    before = ext.model_dump()
    ir = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="6*a + 69*d", op=RelationOp.EQ, rhs="225"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EquivalenceClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                lhs_expression="6*a + 69*d",
                rhs_expression="3*(2*a + 23*d)",
            ),
            EvaluateExpressionClaim(
                claim_id="c_2",
                depends_on=["p_1", "c_1"],
                target_expression="12*(2*a + 23*d)",
                proposed_value="900",
            ),
        ],
        final_claim_id="c_2",
    )
    target = ExtractedTargetSpec(
        source_id="src_qt_0",
        description="Find 12*(2a + 23d).",
        target_expression="12*(2*a + 23*d)",
        answer_type="numeric",
    )
    rep1 = verify_ir(ir, cat, target_spec=target, run_id="run-fixed")
    rep2 = verify_ir(ir, cat, target_spec=target, run_id="run-fixed")

    assert rep1.question_status == QuestionVerificationStatus.VERIFIED
    assert rep1.target_result is not None
    assert rep1.target_result.target_status == TargetStatus.VERIFIED
    assert rep1.target_result.computed_value == "900"
    assert rep1.model_dump(mode="json") == rep2.model_dump(mode="json")
    assert ext.model_dump() == before  # input never mutated


def test_acyclic_dag_with_invalid_intermediate_claim_blocks_downstream() -> None:
    _, cat = _catalog(exprs=["2*x + 3 = 11"])
    ir = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="2*x + 3", op=RelationOp.EQ, rhs="11"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                unknowns=["x"],
                proposed_solution={"x": "5"},  # wrong!
            ),
            EvaluateExpressionClaim(
                claim_id="c_2",
                depends_on=["c_1"],
                target_expression="10*x",
                proposed_value="50",
            ),
        ],
        final_claim_id="c_2",
    )
    rep = verify_ir(ir, cat, run_id="r-invalid-mid")
    assert rep.claim_results[0].status == InferenceOutcomeStatus.CONTRADICTED
    assert rep.claim_results[1].status == InferenceOutcomeStatus.INVALID_DEPENDENCY
    # Intermediate failure does not falsely claim overall INCORRECT without target disproof.
    assert rep.question_status == QuestionVerificationStatus.UNVERIFIABLE


def test_cycle_and_unsupported_ast_construct_handled_safely() -> None:
    _, cat = _catalog(exprs=["2*x = 4"])
    ir_cycle = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="2*x", op=RelationOp.EQ, rhs="4"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1", depends_on=["p_1", "c_2"], target_expression="x", proposed_value="2"
            ),
            EvaluateExpressionClaim(
                claim_id="c_2", depends_on=["c_1"], target_expression="x", proposed_value="2"
            ),
        ],
        final_claim_id="c_1",
    )
    rep_cycle = verify_ir(ir_cycle, cat, run_id="r-cyc")
    assert rep_cycle.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert "cycle" in rep_cycle.reason.lower()

    ir_unsafe = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="2*x", op=RelationOp.EQ, rhs="4"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="eval('1+1')",
                proposed_value="2",
            )
        ],
        final_claim_id="c_1",
    )
    rep_unsafe = verify_ir(ir_unsafe, cat, run_id="r-unsafe")
    assert rep_unsafe.claim_results[0].status == InferenceOutcomeStatus.UNSUPPORTED
    assert rep_unsafe.question_status == QuestionVerificationStatus.UNVERIFIABLE


# ---------------------------------------------------------------------------
# Target, underdetermined, multi-branch & domain tests
# ---------------------------------------------------------------------------


def test_underdetermined_and_multibranch_solutions_preserved() -> None:
    # Underdetermined: a + d = 10 -> target 2*a + 3*d = 20 + d (free parameter preserved)
    _, cat_u = _catalog(exprs=["a + d = 10"])
    ir_u = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="a + d", op=RelationOp.EQ, rhs="10"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                unknowns=["a"],
                proposed_solution={"a": "5"},
            )
        ],
        final_claim_id="c_1",
    )
    rep_u = verify_ir(ir_u, cat_u, run_id="r-under")
    assert rep_u.question_status == QuestionVerificationStatus.UNVERIFIABLE
    param_fact = rep_u.claim_results[0].emitted_facts[0]
    assert isinstance(param_fact.solution, ParameterizedSolution)  # type: ignore[union-attr]
    assert "d" in param_fact.solution.free_parameters  # type: ignore[union-attr]

    # Multi-branch: x^2 = 4 -> {x: -2}, {x: 2}
    _, cat_m = _catalog(exprs=["x**2 = 4"])
    ir_m = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x**2", op=RelationOp.EQ, rhs="4"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                unknowns=["x"],
                proposed_solution={"x": "2"},
                require_unique=True,
            )
        ],
        final_claim_id="c_1",
    )
    rep_m = verify_ir(ir_m, cat_m, run_id="r-multi")
    assert rep_m.question_status == QuestionVerificationStatus.UNVERIFIABLE
    sol_fact = rep_m.claim_results[0].emitted_facts[0]
    assert isinstance(sol_fact.solution, FiniteCompleteSolution)  # type: ignore[union-attr]
    assert len(sol_fact.solution.branches) == 2  # type: ignore[union-attr]


def test_target_spec_mismatch_blocks_false_verification() -> None:
    _, cat = _catalog(exprs=["2*x = 8"])
    ir = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="2*x", op=RelationOp.EQ, rhs="8"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="x",
                proposed_value="4",
            )
        ],
        final_claim_id="c_1",
    )
    wrong_target = ExtractedTargetSpec(
        source_id="src_qt_0",
        description="Find 3*x.",
        target_expression="3*x",
        answer_type="numeric",
    )
    rep = verify_ir(ir, cat, target_spec=wrong_target, run_id="r-tmiss")
    assert rep.question_status == QuestionVerificationStatus.UNVERIFIABLE


def test_ap_needs_no_positivity_and_division_by_unproven_zero_blocked() -> None:
    _, cat_ap = _catalog(exprs=["b - a = c - b"])
    ir_ap = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="b - a", op=RelationOp.EQ, rhs="c - b"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            ProgressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                sequence_terms=["a", "b", "c"],
                proposed_classification="ap",
            )
        ],
        final_claim_id="c_1",
    )
    rep_ap = verify_ir(ir_ap, cat_ap, run_id="r-ap")
    assert rep_ap.question_status == QuestionVerificationStatus.VERIFIED

    # Division by potentially zero denominator without condition -> UNVERIFIABLE
    _, cat_div = _catalog(exprs=["x = 1"])
    ir_div = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x", op=RelationOp.EQ, rhs="1"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EquivalenceClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                lhs_expression="y/y",
                rhs_expression="1",
            )
        ],
        final_claim_id="c_1",
    )
    rep_div = verify_ir(ir_div, cat_div, run_id="r-div")
    assert rep_div.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert rep_div.claim_results[0].conditions_required
