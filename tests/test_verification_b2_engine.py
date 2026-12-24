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


# ---------------------------------------------------------------------------
# Stage B2 Hardening Pass regression tests (Fixes A, B, C & domain context)
# ---------------------------------------------------------------------------


def test_fix_a_domain_enforcement_in_solve_equation() -> None:
    # 1. Positive assumption rejects negative root and verifies unique positive root.
    _, cat_pos = _catalog(text="x is positive", exprs=["x**2 = 4"])
    ir_bad_pos = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x**2", op=RelationOp.EQ, rhs="4"),
                source_id="src_expr_0",
            )
        ],
        assumptions=[
            ProposedAssumption(assumption_id="a_1", kind="positive", symbol="x", source_id="src_qt_0")
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                assumption_ids=["a_1"],
                unknowns=["x"],
                proposed_solution={"x": "-2"},
                require_unique=False,
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_bad_pos, cat_pos, run_id="r-pos-bad").question_status == (
        QuestionVerificationStatus.INCORRECT
    )

    ir_ok_pos = ir_bad_pos.model_copy(
        update={
            "claims": [
                SolveEquationClaim(
                    claim_id="c_1",
                    depends_on=["p_1"],
                    assumption_ids=["a_1"],
                    unknowns=["x"],
                    proposed_solution={"x": "2"},
                    require_unique=True,
                )
            ]
        }
    )
    rep_ok = verify_ir(ir_ok_pos, cat_pos, run_id="r-pos-ok")
    assert rep_ok.question_status == QuestionVerificationStatus.VERIFIED
    assert "filtered" in rep_ok.claim_results[0].reason

    # 2. Negative assumption rejects positive root.
    _, cat_neg = _catalog(text="x is negative", exprs=["x**2 = 4"])
    ir_bad_neg = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x**2", op=RelationOp.EQ, rhs="4"),
                source_id="src_expr_0",
            )
        ],
        assumptions=[
            ProposedAssumption(assumption_id="a_1", kind="negative", symbol="x", source_id="src_qt_0")
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                assumption_ids=["a_1"],
                unknowns=["x"],
                proposed_solution={"x": "2"},
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_bad_neg, cat_neg, run_id="r-neg-bad").question_status == (
        QuestionVerificationStatus.INCORRECT
    )

    # 3. Nonzero assumption rejects zero root.
    _, cat_nz = _catalog(text="x != 0", exprs=["x*(x - 2) = 0"])
    ir_bad_nz = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x*(x - 2)", op=RelationOp.EQ, rhs="0"),
                source_id="src_expr_0",
            )
        ],
        assumptions=[
            ProposedAssumption(assumption_id="a_1", kind="nonzero", symbol="x", source_id="src_qt_0")
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                assumption_ids=["a_1"],
                unknowns=["x"],
                proposed_solution={"x": "0"},
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_bad_nz, cat_nz, run_id="r-nz-bad").question_status == (
        QuestionVerificationStatus.INCORRECT
    )

    # 4. Integer assumption rejects non-integer root 3/2.
    _, cat_int = _catalog(text="x is an integer", exprs=["2*x = 3"])
    ir_bad_int = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="2*x", op=RelationOp.EQ, rhs="3"),
                source_id="src_expr_0",
            )
        ],
        assumptions=[
            ProposedAssumption(assumption_id="a_1", kind="integer", symbol="x", source_id="src_qt_0")
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                assumption_ids=["a_1"],
                unknowns=["x"],
                proposed_solution={"x": "3/2"},
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_bad_int, cat_int, run_id="r-int-bad").question_status == (
        QuestionVerificationStatus.INCORRECT
    )

    # 5. Real domain rejects complex root of x^2 + 1 = 0.
    _, cat_real = _catalog(text="x is a real number", exprs=["x**2 + 1 = 0"])
    ir_real = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x**2 + 1", op=RelationOp.EQ, rhs="0"),
                source_id="src_expr_0",
            )
        ],
        assumptions=[
            ProposedAssumption(assumption_id="a_1", kind="real", symbol="x", source_id="src_qt_0")
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                assumption_ids=["a_1"],
                unknowns=["x"],
                proposed_solution={"x": "1"},
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_real, cat_real, run_id="r-real-bad").question_status == (
        QuestionVerificationStatus.INCORRECT
    )


def test_fix_b_boolean_true_false_and_rational_identity_safety() -> None:
    # Rational identity (x - 1)/(x - 1) = 1: no AttributeError crash!
    _, cat_id = _catalog(exprs=["(x - 1)/(x - 1) = 1"])
    ir_excl = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="(x - 1)/(x - 1)", op=RelationOp.EQ, rhs="1"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                unknowns=["x"],
                proposed_solution={"x": "1"},
            )
        ],
        final_claim_id="c_1",
    )
    rep_excl = verify_ir(ir_excl, cat_id, run_id="r-id-excl")
    assert rep_excl.question_status == QuestionVerificationStatus.INCORRECT
    assert "x - 1 != 0" in rep_excl.claim_results[0].conditions_required

    ir_outside = ir_excl.model_copy(
        update={
            "claims": [
                SolveEquationClaim(
                    claim_id="c_1",
                    depends_on=["p_1"],
                    unknowns=["x"],
                    proposed_solution={"x": "2"},
                )
            ]
        }
    )
    rep_out = verify_ir(ir_outside, cat_id, run_id="r-id-out")
    assert rep_out.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert "x - 1 != 0" in rep_out.claim_results[0].conditions_required

    # BooleanTrue: x = x
    _, cat_t = _catalog(exprs=["x = x"])
    ir_t = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="x", op=RelationOp.EQ, rhs="x"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                unknowns=["x"],
                proposed_solution={"x": "5"},
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_t, cat_t, run_id="r-bool-t").question_status == (
        QuestionVerificationStatus.UNVERIFIABLE
    )

    # BooleanFalse: 1 = 2
    _, cat_f = _catalog(exprs=["1 = 2"])
    ir_f = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="1", op=RelationOp.EQ, rhs="2"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            SolveEquationClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                unknowns=["x"],
                proposed_solution={"x": "1"},
            )
        ],
        final_claim_id="c_1",
    )
    assert verify_ir(ir_f, cat_f, run_id="r-bool-f").question_status == (
        QuestionVerificationStatus.INCORRECT
    )


def test_fix_c_progression_checks_all_branches_and_disagreements() -> None:
    # (a - 1)*(a - 2) = 0 with [a, 2, 3]: a=1 is AP, a=2 is NOT AP -> UNVERIFIABLE!
    _, cat_dis = _catalog(exprs=["(a - 1)*(a - 2) = 0"])
    ir_dis = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="(a - 1)*(a - 2)", op=RelationOp.EQ, rhs="0"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            ProgressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                sequence_terms=["a", "2", "3"],
                proposed_classification="ap",
            )
        ],
        final_claim_id="c_1",
    )
    rep_dis = verify_ir(ir_dis, cat_dis, run_id="r-prog-dis")
    assert rep_dis.question_status == QuestionVerificationStatus.UNVERIFIABLE

    # Multiple branches ALL satisfying AP: [a, 3, 6 - a] always has equal diffs (3 - a)
    _, cat_all = _catalog(exprs=["(a - 2)*(a - 4) = 0"])
    ir_all = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="(a - 2)*(a - 4)", op=RelationOp.EQ, rhs="0"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            ProgressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                sequence_terms=["a", "3", "6 - a"],
                proposed_classification="ap",
            )
        ],
        final_claim_id="c_1",
    )
    rep_all = verify_ir(ir_all, cat_all, run_id="r-prog-all")
    assert rep_all.question_status == QuestionVerificationStatus.VERIFIED


def test_domain_context_separates_positive_and_negative_symbols() -> None:
    from app.verification.ir import VerifiedDomainConditionFact
    from app.verification.provenance import _build_domain_context

    facts = [
        VerifiedDomainConditionFact(
            fact_id="f_1",
            run_id="r1",
            symbol="p",
            condition="positive",
            established_by="extracted_source",
        ),
        VerifiedDomainConditionFact(
            fact_id="f_2",
            run_id="r1",
            symbol="n",
            condition="negative",
            established_by="extracted_source",
        ),
    ]
    pos_syms, neg_syms, nz_exprs = _build_domain_context(facts)
    assert pos_syms == {"p"}
    assert neg_syms == {"n"}
    assert "n" not in pos_syms
    assert "p" not in neg_syms
    assert any(str(e) == "n" for e in nz_exprs)


def test_candidate_solution_does_not_claim_completeness_when_require_unique_false() -> None:
    _, cat = _catalog(exprs=["x**2 = 4"])
    ir = VerificationIR(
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
                require_unique=False,
            )
        ],
        final_claim_id="c_1",
    )
    rep = verify_ir(ir, cat, run_id="r-cand")
    assert rep.question_status == QuestionVerificationStatus.UNVERIFIABLE
    sol_fact = rep.claim_results[0].emitted_facts[0]
    assert isinstance(sol_fact.solution, FiniteCompleteSolution)  # type: ignore[union-attr]
    assert len(sol_fact.solution.branches) == 2  # type: ignore[union-attr]

