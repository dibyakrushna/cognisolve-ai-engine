"""Stage B1 unit tests: Verification IR, VerifiedFact, SourceCatalog, and DAG validation."""

from pydantic import TypeAdapter, ValidationError
import pytest

from app.extraction.schemas import ExtractedQuestion, ExtractedTable, MCQOption, QuestionType
from app.verification.ir import (
    ClaimOutcome,
    ClaimStatus,
    DAGValidationError,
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
    RelationOp,
    SolutionSet,
    SolveEquationClaim,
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
from app.verification.source_catalog import SourceKind, build_source_catalog


def _sample_premise(pid: str = "p_1", sid: str = "src_expr_0") -> PremiseNode:
    return PremiseNode(
        premise_id=pid,
        relation=MathRelation(lhs="6*a + 69*d", op=RelationOp.EQ, rhs="225"),
        source_id=sid,
    )


# ---------------------------------------------------------------------------
# Trust boundary & schema validation
# ---------------------------------------------------------------------------


def test_llm_input_schemas_forbid_authority_fields() -> None:
    # PremiseNode must reject LLM-injected grounding_status or extra fields.
    with pytest.raises(ValidationError):
        PremiseNode.model_validate(
            {
                "premise_id": "p_1",
                "relation": {"lhs": "x", "op": "=", "rhs": "1"},
                "source_id": "src_expr_0",
                "grounding_status": "verified_exact",
            }
        )

    # ProposedAssumption must reject LLM-injected provenance.
    with pytest.raises(ValidationError):
        ProposedAssumption.model_validate(
            {
                "assumption_id": "a_1",
                "kind": "nonzero",
                "symbol": "q",
                "provenance": "extracted",
            }
        )


def test_discriminated_unions_select_exact_types() -> None:
    claim_adapter = TypeAdapter(VerificationClaim)
    parsed_eval = claim_adapter.validate_python(
        {
            "kind": "evaluate_expression",
            "claim_id": "c_1",
            "depends_on": ["p_1"],
            "target_expression": "12*(2*a + 23*d)",
            "proposed_value": "900",
        }
    )
    assert isinstance(parsed_eval, EvaluateExpressionClaim)

    parsed_prog = claim_adapter.validate_python(
        {
            "kind": "progression",
            "claim_id": "c_2",
            "depends_on": ["p_1"],
            "sequence_terms": ["1", "2", "3"],
            "proposed_classification": "ap",
        }
    )
    assert isinstance(parsed_prog, ProgressionClaim)

    parsed_solve = claim_adapter.validate_python(
        {
            "kind": "solve_equation",
            "claim_id": "c_3",
            "depends_on": ["p_1"],
            "unknowns": ["x"],
            "proposed_solution": {"x": "4"},
        }
    )
    assert isinstance(parsed_solve, SolveEquationClaim)

    parsed_eq = claim_adapter.validate_python(
        {
            "kind": "equivalence",
            "claim_id": "c_4",
            "depends_on": ["p_1"],
            "lhs_expression": "(x+1)**2",
            "rhs_expression": "x**2 + 2*x + 1",
        }
    )
    assert isinstance(parsed_eq, EquivalenceClaim)


def test_distinct_solution_set_representations() -> None:
    sol_adapter = TypeAdapter(SolutionSet)

    fin = sol_adapter.validate_python(
        {"kind": "finite_complete", "branches": [{"x": "2"}, {"x": "-2"}]}
    )
    assert isinstance(fin, FiniteCompleteSolution)
    assert len(fin.branches) == 2

    param = sol_adapter.validate_python(
        {
            "kind": "parameterized",
            "free_parameters": ["d"],
            "bindings": {"a": "75/2 - 23*d/2"},
        }
    )
    assert isinstance(param, ParameterizedSolution)
    assert param.free_parameters == ["d"]

    inc = sol_adapter.validate_python(
        {"kind": "incomplete", "reason": "branch_limit_exceeded"}
    )
    assert isinstance(inc, IncompleteSolution)
    assert inc.partial_branches == []


def test_verified_facts_are_frozen_run_scoped_and_discriminated() -> None:
    fact_adapter = TypeAdapter(VerifiedFact)
    rel = VerifiedRelationFact(
        fact_id="f_1",
        run_id="run-123",
        derived_from=("p_1",),
        relation=MathRelation(lhs="x", op=RelationOp.EQ, rhs="4"),
        origin="grounded_premise",
    )
    assign = VerifiedAssignmentFact(
        fact_id="f_2",
        run_id="run-123",
        derived_from=("f_1",),
        solution=FiniteCompleteSolution(branches=[{"x": "4"}]),
    )
    expr_val = VerifiedExpressionValueFact(
        fact_id="f_3",
        run_id="run-123",
        derived_from=("f_2",),
        expression="2*x",
        value="8",
        holds_over="unique_solution",
    )
    cls_fact = VerifiedClassificationFact(
        fact_id="f_4",
        run_id="run-123",
        derived_from=("p_1",),
        terms=("1", "3", "5"),
        classification="ap",
    )
    dom = VerifiedDomainConditionFact(
        fact_id="f_5",
        run_id="run-123",
        symbol="q",
        condition="nonzero",
        established_by="extracted_source",
    )

    for f in (rel, assign, expr_val, cls_fact, dom):
        roundtrip = fact_adapter.validate_python(f.model_dump())
        assert roundtrip.run_id == "run-123"
        with pytest.raises(ValidationError):
            f.run_id = "tampered"  # type: ignore[misc]

    outcome = ClaimOutcome(
        claim_id="c_1",
        run_id="run-123",
        status=ClaimStatus.VERIFIED,
        emitted_facts=(expr_val,),
        reason="ok",
    )
    assert outcome.emitted_facts[0].fact_id == "f_3"


def test_extracted_target_spec_is_separate_and_strict() -> None:
    spec = ExtractedTargetSpec(
        source_id="src_qt_0",
        description="Find the sum of first 24 terms.",
        target_expression="S_24",
        answer_type="numeric",
    )
    assert spec.answer_type == "numeric"
    with pytest.raises(ValidationError):
        ExtractedTargetSpec.model_validate(
            {
                "source_id": "src_qt_0",
                "description": "Find x",
                "answer_type": "numeric",
                "proposed_answer": "4",
            }
        )


# ---------------------------------------------------------------------------
# Deterministic source catalog
# ---------------------------------------------------------------------------


def test_source_catalog_is_deterministic_and_propagates_uncertainty() -> None:
    ext = ExtractedQuestion(
        question_text="Find x if 2x + 3 = 11.",
        question_type=QuestionType.MCQ,
        mathematical_expressions=["2x + 3 = 11"],
        mcq_options=[
            MCQOption(label="(a)", text="4", is_uncertain=False),
            MCQOption(label="(b)", text="5", is_uncertain=True),
        ],
        tables=[ExtractedTable(headers=["k", "v"], rows=[["1", "2"]])],
        diagram_descriptions=["Right triangle ABC"],
    )
    cat1 = build_source_catalog(ext)
    cat2 = build_source_catalog(ext)

    assert cat1.catalog_id == cat2.catalog_id
    assert list(cat1.spans.keys()) == list(cat2.spans.keys())
    assert cat1.get("src_qt_0") is not None
    assert cat1.get("src_expr_0").kind == SourceKind.MATH_EXPRESSION  # type: ignore[union-attr]
    assert cat1.get("src_opt_a").is_uncertain is False  # type: ignore[union-attr]
    assert cat1.get("src_opt_b").is_uncertain is True  # type: ignore[union-attr]
    assert cat1.get("src_tbl_0_0_1").text == "2"  # type: ignore[union-attr]
    assert cat1.get("src_diag_0").kind == SourceKind.DIAGRAM_DESCRIPTION  # type: ignore[union-attr]

    # Frozen immutability
    with pytest.raises(ValidationError):
        cat1.spans["src_qt_0"].text = "mutated"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# DAG validation constraints
# ---------------------------------------------------------------------------


def test_dag_valid_and_deterministic_topological_order() -> None:
    p1 = _sample_premise("p_1")
    c_a = EquivalenceClaim(
        claim_id="c_a",
        depends_on=["p_1"],
        lhs_expression="6*a + 69*d",
        rhs_expression="3*(2*a + 23*d)",
    )
    c_b = EvaluateExpressionClaim(
        claim_id="c_b",
        depends_on=["p_1"],
        target_expression="2*a + 23*d",
        proposed_value="75",
    )
    c_final = EvaluateExpressionClaim(
        claim_id="c_final",
        depends_on=["c_a", "c_b"],
        target_expression="12*(2*a + 23*d)",
        proposed_value="900",
    )
    ir1 = VerificationIR(premises=[p1], claims=[c_final, c_b, c_a], final_claim_id="c_final")
    ir2 = VerificationIR(premises=[p1], claims=[c_a, c_final, c_b], final_claim_id="c_final")

    res1 = validate_verification_dag(ir1)
    res2 = validate_verification_dag(ir2)
    assert res1.topological_order == ("c_a", "c_b", "c_final")
    assert res1.topological_order == res2.topological_order
    assert res1.max_depth == 2
    assert res1.edge_count == 4


def test_dag_rejects_duplicate_ids() -> None:
    ir = VerificationIR(
        premises=[_sample_premise("p_1"), _sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc:
        validate_verification_dag(ir)
    assert exc.value.code == "duplicate_id"


def test_dag_rejects_unknown_dependency_and_unknown_assumption() -> None:
    ir_dep = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_missing"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc:
        validate_verification_dag(ir_dep)
    assert exc.value.code == "unknown_dependency"

    ir_assump = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                assumption_ids=["a_missing"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc2:
        validate_verification_dag(ir_assump)
    assert exc2.value.code == "unknown_assumption"


def test_dag_rejects_self_dependency_and_cycles() -> None:
    ir_self = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["c_1"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc:
        validate_verification_dag(ir_self)
    assert exc.value.code == "self_dependency"

    ir_cycle = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1", "c_2"],
                target_expression="x",
                proposed_value="1",
            ),
            EvaluateExpressionClaim(
                claim_id="c_2",
                depends_on=["c_1"],
                target_expression="x",
                proposed_value="1",
            ),
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc2:
        validate_verification_dag(ir_cycle)
    assert exc2.value.code == "cycle_detected"


def test_dag_rejects_invalid_assumption_in_depends_on() -> None:
    ir = VerificationIR(
        premises=[_sample_premise("p_1")],
        assumptions=[ProposedAssumption(assumption_id="a_1", kind="nonzero", symbol="q")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["a_1"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc:
        validate_verification_dag(ir)
    assert exc.value.code == "invalid_dependency_type"


def test_dag_rejects_orphaned_claim_and_unknown_final_claim() -> None:
    # A valid premises list exists, but a claim has no valid premise ancestor -> cycle or orphan.
    ir_no_premise = VerificationIR(
        premises=[],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["c_2"],
                target_expression="x",
                proposed_value="1",
            ),
            EvaluateExpressionClaim(
                claim_id="c_2",
                depends_on=["c_1"],
                target_expression="x",
                proposed_value="1",
            ),
        ],
        final_claim_id="c_1",
    )
    with pytest.raises(DAGValidationError) as exc:
        validate_verification_dag(ir_no_premise)
    assert exc.value.code == "cycle_detected"

    ir_bad_final = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_99",
    )
    with pytest.raises(DAGValidationError) as exc2:
        validate_verification_dag(ir_bad_final)
    assert exc2.value.code == "unknown_final_claim"


def test_dag_enforces_size_and_depth_limits() -> None:
    ir = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="x",
                proposed_value="1",
            ),
            EvaluateExpressionClaim(
                claim_id="c_2",
                depends_on=["c_1"],
                target_expression="x",
                proposed_value="1",
            ),
            EvaluateExpressionClaim(
                claim_id="c_3",
                depends_on=["c_2"],
                target_expression="x",
                proposed_value="1",
            ),
        ],
        final_claim_id="c_3",
    )
    with pytest.raises(DAGValidationError) as exc_depth:
        validate_verification_dag(ir, max_depth=2)
    assert exc_depth.value.code == "graph_limit_exceeded"

    with pytest.raises(DAGValidationError) as exc_claims:
        validate_verification_dag(ir, max_claims=2)
    assert exc_claims.value.code == "graph_limit_exceeded"

    with pytest.raises(DAGValidationError) as exc_edges:
        validate_verification_dag(ir, max_edges=2)
    assert exc_edges.value.code == "graph_limit_exceeded"


# ---------------------------------------------------------------------------
# Stage B1 Final Schema Hardening tests
# ---------------------------------------------------------------------------


def test_inferred_and_grounded_relation_provenance_validation() -> None:
    rel = MathRelation(lhs="x", op=RelationOp.EQ, rhs="4")

    # Inferred relation with empty derived_from must fail.
    with pytest.raises(ValidationError):
        VerifiedRelationFact(
            fact_id="f_1",
            run_id="r1",
            derived_from=(),
            relation=rel,
            origin="inferred",
        )

    # Valid inferred relation with dependencies passes.
    ok_inf = VerifiedRelationFact(
        fact_id="f_2",
        run_id="r1",
        derived_from=("p_1", "c_1"),
        relation=rel,
        origin="inferred",
    )
    assert ok_inf.derived_from == ("p_1", "c_1")

    # Grounded premise without src_/p_ provenance must fail.
    with pytest.raises(ValidationError):
        VerifiedRelationFact(
            fact_id="f_3",
            run_id="r1",
            derived_from=(),
            relation=rel,
            origin="grounded_premise",
        )


def test_domain_condition_requires_symbol_or_expression() -> None:
    with pytest.raises(ValidationError):
        VerifiedDomainConditionFact(
            fact_id="f_1",
            run_id="r1",
            symbol=None,
            expression=None,
            condition="nonzero",
            established_by="extracted_source",
        )


def test_parameterized_solution_validation() -> None:
    # Free variable overlapping binding key must fail.
    with pytest.raises(ValidationError):
        ParameterizedSolution(free_parameters=["x"], bindings={"x": "x + 1"})

    # Duplicate free parameters must fail.
    with pytest.raises(ValidationError):
        ParameterizedSolution(free_parameters=["d", "d"], bindings={"a": "10 - d"})


def test_finite_solution_validation() -> None:
    # Inconsistent keys across branches must fail.
    with pytest.raises(ValidationError):
        FiniteCompleteSolution(branches=[{"x": "1"}, {"y": "2"}])

    # Duplicate branches must fail.
    with pytest.raises(ValidationError):
        FiniteCompleteSolution(branches=[{"x": "1"}, {"x": "1"}])


def test_dag_deduplicates_duplicate_dependencies() -> None:
    ir = VerificationIR(
        premises=[_sample_premise("p_1")],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1", "p_1"],
                target_expression="x",
                proposed_value="1",
            )
        ],
        final_claim_id="c_1",
    )
    dag = validate_verification_dag(ir)
    assert dag.edge_count == 1
    assert dag.topological_order == ("c_1",)


def test_source_catalog_label_collisions_and_empty_uncertain_option() -> None:
    ext = ExtractedQuestion(
        question_text="Choose the right value.",
        question_type=QuestionType.MCQ,
        mcq_options=[
            MCQOption(label="a", text="1"),
            MCQOption(label="(a)", text="2"),
            MCQOption(label="a!", text="", is_uncertain=True),
        ],
    )
    cat = build_source_catalog(ext)
    assert list(cat.spans.keys()) == ["src_qt_0", "src_opt_a", "src_opt_a_1", "src_opt_a_2"]
    empty_span = cat.get("src_opt_a_2")
    assert empty_span is not None
    assert empty_span.text == "[unreadable]"
    assert empty_span.is_uncertain is True
    assert empty_span.is_placeholder is True

