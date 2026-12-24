"""Stage C3 unit and validation tests covering all 14 required rich extraction scenarios."""

import json

from pydantic import ValidationError
import pytest

from app.extraction.prompts import (
    EXTRACTION_PROMPT_VERSION,
    MULTI_EXTRACTION_PROMPT_VERSION,
    RICH_EXTRACTION_PROMPT_VERSION,
    build_rich_extraction_prompt,
)
from app.extraction.rich_schemas import (
    EvidenceType,
    MAX_EVIDENCE_ITEMS,
    MAX_RICH_TEXT_CHARS,
    MAX_SHARED_CONTEXTS,
    MAX_TABLE_ROWS,
    SharedContext,
    SharedContextType,
    SourceRegion,
    StructuredEvidence,
    SubQuestionNode,
    SubQuestionRelation,
    TranscriptionStatus,
)
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractedTable,
    MultiQuestionExtractionPayload,
    QuestionType,
)
from app.extraction.validator import (
    parse_extracted_question,
    validate_extraction,
    validate_shared_contexts,
)
from app.schemas.classification import (
    QuestionClassification,
    QuestionDomain,
    TaskIntent,
    VerificationApplicability,
)


def _issue_codes(result) -> set[str]:
    return {i.code for i in result.issues}


# 1. Diagram with labelled geometry
def test_c3_diagram_with_labelled_geometry() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Find hypotenuse AC of right triangle ABC.",
        question_type=QuestionType.DIAGRAM_BASED,
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_tri",
                evidence_type=EvidenceType.GEOMETRY,
                transcription_status=TranscriptionStatus.VISIBLE,
                description="Right triangle ABC with right angle at B.",
                structured_data={"vertices": ["A", "B", "C"], "AB": "6 cm", "BC": "8 cm"},
                source_region=SourceRegion(x0=0.1, y0=0.2, x1=0.6, y1=0.7),
                extraction_confidence=0.92,
            )
        ],
    )
    res = validate_extraction(q)
    assert res.is_valid is True
    assert res.needs_review is False


# 2. Graph with axes, units, and plotted values
def test_c3_graph_with_axes_units_and_values() -> None:
    q = ExtractedQuestion(
        question_id="q2",
        question_text="Find the velocity at t = 4 s from the position-time graph.",
        question_type=QuestionType.DIAGRAM_BASED,
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_graph",
                evidence_type=EvidenceType.GRAPH,
                transcription_status=TranscriptionStatus.VISIBLE,
                description="Linear position-time graph.",
                structured_data={
                    "x_axis": {"label": "time", "unit": "s"},
                    "y_axis": {"label": "position", "unit": "m"},
                    "points": [[0, 0], [4, 20]],
                },
            )
        ],
    )
    res = validate_extraction(q)
    assert res.is_valid is True
    assert res.needs_review is False


# 3. Table with headers and multiple rows (plus dimension mismatch check)
def test_c3_table_headers_rows_and_dimension_validation() -> None:
    q_ok = ExtractedQuestion(
        question_id="q3",
        question_text="Which quarter had the highest sales?",
        question_type=QuestionType.TABLE_BASED,
        tables=[
            ExtractedTable(
                title="Sales",
                headers=["Quarter", "Revenue"],
                rows=[["Q1", "10"], ["Q2", "20"]],
            )
        ],
    )
    res_ok = validate_extraction(q_ok)
    assert res_ok.is_valid is True
    assert res_ok.needs_review is False

    q_bad = q_ok.model_copy(
        update={
            "tables": [
                ExtractedTable(
                    title="Broken",
                    headers=["A", "B"],
                    rows=[["1", "2"], ["3"]],
                )
            ]
        }
    )
    res_bad = validate_extraction(q_bad)
    assert "TABLE_ROW_DIMENSION_MISMATCH" in _issue_codes(res_bad)
    assert res_bad.needs_review is True


# 4. Code-tracing question preserving indentation and symbols
def test_c3_code_tracing_preserves_indentation() -> None:
    snippet = "def f(n):\n    if n <= 1:\n        return 1\n    return n * f(n - 1)"
    q = ExtractedQuestion(
        question_id="q4",
        question_text="What does f(4) return?",
        question_type=QuestionType.SHORT_ANSWER,
        code_language="python",
        code_snippets=[snippet],
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_code",
                evidence_type=EvidenceType.CODE,
                description="Python recursive factorial function",
                structured_data={"language": "python", "code": snippet},
            )
        ],
        classification=QuestionClassification(
            primary_domain=QuestionDomain.COMPUTER_SCIENCE,
            task_intents=[TaskIntent.CODE_TRACE],
            proposed_applicability=VerificationApplicability.NOT_APPLICABLE,
            source="extraction",
        ),
    )
    res = validate_extraction(q)
    assert res.is_valid is True
    assert "    if n <= 1:" in q.code_snippets[0]


# 5. Chemical formula and reaction notation
def test_c3_chemical_formula_and_reaction_notation() -> None:
    q = ExtractedQuestion(
        question_id="q5",
        question_text="Balance the chemical equation.",
        question_type=QuestionType.SHORT_ANSWER,
        chemical_expressions=["H2(g) + O2(g) -> H2O(l)", "SO4^2-"],
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_chem",
                evidence_type=EvidenceType.CHEMISTRY,
                description="Unbalanced combustion reaction",
                structured_data={"arrow": "->", "species": ["H2(g)", "O2(g)", "H2O(l)"]},
            )
        ],
    )
    res = validate_extraction(q)
    assert res.is_valid is True
    assert "H2(g) + O2(g) -> H2O(l)" in q.chemical_expressions


# 6. Shared passage followed by multiple questions
def test_c3_shared_passage_referenced_by_multiple_questions() -> None:
    payload = MultiQuestionExtractionPayload(
        shared_contexts=[
            SharedContext(
                context_id="ctx_passage_1",
                context_type=SharedContextType.PASSAGE,
                title="Harbor Seawall",
                content="After three winter storms, the town built a seawall in 2019.",
            )
        ],
        questions=[
            ExtractedQuestion(
                question_id="q1",
                question_text="Why was the seawall built?",
                shared_context_ids=["ctx_passage_1"],
            ),
            ExtractedQuestion(
                question_id="q2",
                question_text="In what year was it approved?",
                shared_context_ids=["ctx_passage_1"],
            ),
        ],
    )
    ctx_ids, ctx_issues = validate_shared_contexts(payload.shared_contexts)
    assert ctx_issues == []
    for q in payload.questions:
        res = validate_extraction(q, available_shared_context_ids=ctx_ids)
        assert res.is_valid is True
        assert res.needs_review is False


# 7. Multipart question with independent subparts
def test_c3_multipart_independent_subparts() -> None:
    q = ExtractedQuestion(
        question_id="q7",
        question_text="For y = 2x + 3: (a) find slope, (b) find y-intercept.",
        sub_questions=[
            SubQuestionNode(
                sub_question_id="q7_a",
                label="(a)",
                text="Find the slope.",
                order=1,
                relation=SubQuestionRelation.INDEPENDENT,
            ),
            SubQuestionNode(
                sub_question_id="q7_b",
                label="(b)",
                text="Find the y-intercept.",
                order=2,
                relation=SubQuestionRelation.INDEPENDENT,
            ),
        ],
    )
    res = validate_extraction(q)
    assert res.is_valid is True
    assert res.needs_review is False


# 8. Multipart question with dependent subparts
def test_c3_multipart_dependent_subparts() -> None:
    q = ExtractedQuestion(
        question_id="q8",
        question_text="(a) Find acceleration. (b) Using (a), find velocity after 4 s.",
        sub_questions=[
            SubQuestionNode(sub_question_id="q8_a", label="(a)", text="Find acceleration.", order=1),
            SubQuestionNode(
                sub_question_id="q8_b",
                label="(b)",
                text="Find velocity after 4 s.",
                order=2,
                relation=SubQuestionRelation.DEPENDENT,
                depends_on=["q8_a"],
            ),
        ],
    )
    res = validate_extraction(q)
    assert res.is_valid is True
    assert res.needs_review is False


# 9. Unreadable or ambiguous visual evidence
def test_c3_unreadable_visual_evidence_triggers_review() -> None:
    q = ExtractedQuestion(
        question_id="q9",
        question_text="Read bar 2025 from the cropped chart.",
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_crop",
                evidence_type=EvidenceType.CHART,
                transcription_status=TranscriptionStatus.UNCERTAIN,
                description="Top of bar 2025 is cropped.",
                is_uncertain=True,
                uncertainty_note="Axis value unreadable",
            )
        ],
    )
    res = validate_extraction(q)
    assert "UNCERTAIN_EVIDENCE" in _issue_codes(res)
    assert res.needs_review is True


# 10. Missing or malformed evidence references
def test_c3_dangling_shared_context_and_evidence_refs_rejected() -> None:
    q = ExtractedQuestion(
        question_id="q10",
        question_text="Answer using missing references.",
        shared_context_ids=["ctx_missing"],
        sub_questions=[
            SubQuestionNode(
                sub_question_id="q10_a",
                label="(a)",
                text="Use ev_missing.",
                evidence_ids=["ev_missing"],
                depends_on=["q10_missing"],
            )
        ],
    )
    res = validate_extraction(q, available_shared_context_ids=set())
    codes = _issue_codes(res)
    assert res.is_valid is False
    assert "DANGLING_SHARED_CONTEXT_REF" in codes
    assert "DANGLING_EVIDENCE_REF" in codes
    assert "DANGLING_SUB_QUESTION_REF" in codes


# 11. Duplicate IDs
def test_c3_duplicate_ids_detected() -> None:
    _, ctx_issues = validate_shared_contexts(
        [
            SharedContext(context_id="dup", context_type=SharedContextType.PASSAGE, content="A"),
            SharedContext(context_id="dup", context_type=SharedContextType.PASSAGE, content="B"),
        ]
    )
    assert any(i.code == "DUPLICATE_SHARED_CONTEXT_ID" for i in ctx_issues)

    q = ExtractedQuestion(
        question_id="q11",
        question_text="Duplicate IDs test.",
        evidence_items=[
            StructuredEvidence(evidence_id="ev1", evidence_type=EvidenceType.DIAGRAM),
            StructuredEvidence(evidence_id="ev1", evidence_type=EvidenceType.TABLE),
        ],
        sub_questions=[
            SubQuestionNode(sub_question_id="s1", label="(a)", text="One"),
            SubQuestionNode(sub_question_id="s1", label="(b)", text="Two"),
        ],
    )
    codes = _issue_codes(validate_extraction(q))
    assert "DUPLICATE_EVIDENCE_ID" in codes
    assert "DUPLICATE_SUB_QUESTION_ID" in codes


# 12. Invalid dependency cycle & self-dependency
def test_c3_dependency_cycle_and_self_dependency_detected() -> None:
    q = ExtractedQuestion(
        question_id="q12",
        question_text="Cycle test.",
        sub_questions=[
            SubQuestionNode(sub_question_id="a", label="(a)", text="A", depends_on=["b"]),
            SubQuestionNode(sub_question_id="b", label="(b)", text="B", depends_on=["a"]),
        ],
    )
    res = validate_extraction(q)
    assert res.is_valid is False
    assert "SUB_QUESTION_DEPENDENCY_CYCLE" in _issue_codes(res)

    q_self = ExtractedQuestion(
        question_id="q12s",
        question_text="Self dep test.",
        sub_questions=[
            SubQuestionNode(sub_question_id="a", label="(a)", text="A", depends_on=["a"]),
        ],
    )
    assert "SUB_QUESTION_SELF_DEPENDENCY" in _issue_codes(validate_extraction(q_self))


# 13. Oversized or malformed rich extraction payload
def test_c3_oversized_and_malformed_bounds() -> None:
    with pytest.raises(ValidationError):
        SourceRegion(x0=0.8, y0=0.1, x1=0.2, y1=0.9)

    with pytest.raises(ValidationError):
        SharedContext(
            context_id="big",
            context_type=SharedContextType.PASSAGE,
            content="x" * (MAX_RICH_TEXT_CHARS + 1),
        )

    too_many_ctx = [
        SharedContext(context_id=f"c{i}", context_type=SharedContextType.PASSAGE, content="ok")
        for i in range(MAX_SHARED_CONTEXTS + 1)
    ]
    _, ctx_issues = validate_shared_contexts(too_many_ctx)
    assert any(i.code == "TOO_MANY_SHARED_CONTEXTS" for i in ctx_issues)

    q_ev = ExtractedQuestion(
        question_id="q13",
        question_text="Oversized.",
        evidence_items=[
            StructuredEvidence(evidence_id=f"e{i}", evidence_type=EvidenceType.OTHER)
            for i in range(MAX_EVIDENCE_ITEMS + 1)
        ],
        tables=[ExtractedTable(headers=["A"], rows=[["1"]] * (MAX_TABLE_ROWS + 1))],
    )
    codes = _issue_codes(validate_extraction(q_ev))
    assert "TOO_MANY_EVIDENCE_ITEMS" in codes
    assert "TABLE_TOO_MANY_ROWS" in codes


# 14. Legacy extraction response without rich fields remains valid
def test_c3_legacy_extraction_payload_backward_compatible() -> None:
    legacy_json = json.dumps(
        {
            "question_text": "Solve 2x + 3 = 7.",
            "question_type": "numerical",
            "subject": "Mathematics",
            "mathematical_expressions": ["2*x + 3 = 7"],
        }
    )
    q = parse_extracted_question(legacy_json)
    assert q.shared_context_ids == []
    assert q.evidence_items == []
    assert q.sub_questions == []
    assert q.code_snippets == []
    assert q.chemical_expressions == []
    assert validate_extraction(q).is_valid is True


def test_c3_prompt_version_preserves_production_defaults() -> None:
    assert EXTRACTION_PROMPT_VERSION == "1.0.0"
    assert MULTI_EXTRACTION_PROMPT_VERSION == "2.0.0"
    assert RICH_EXTRACTION_PROMPT_VERSION == "3.0.0"
    ver, prompt = build_rich_extraction_prompt(extraction_instruction="Keep code blocks intact.")
    assert ver == "3.0.0"
    assert "visible" in prompt and "transcribed" in prompt and "inferred" in prompt and "uncertain" in prompt
    assert "<extraction_instruction>Keep code blocks intact.</extraction_instruction>" in prompt
