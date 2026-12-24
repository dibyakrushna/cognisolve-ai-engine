"""Stage C4.2 integration tests for opt-in prompt v3.0.0, budget enforcement, and subanswers."""

import json

import pytest

from app.extraction.rich_schemas import (
    EvidenceType,
    SharedContext,
    SharedContextType,
    StructuredEvidence,
    SubQuestionNode,
    SubQuestionRelation,
    TranscriptionStatus,
)
from app.extraction.schemas import ExtractedQuestion, ExtractedTable, QuestionType
from app.governance.engine import RuntimePolicyEngine
from app.governance.schemas import GovernanceDecision
from app.providers.base import ProviderResponse
from app.reasoning.context_builder import build_reasoning_context
from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
    REASONING_PROMPT_VERSION_V2,
    REASONING_PROMPT_VERSION_V3,
    build_reasoning_prompts,
    get_reasoning_response_schema,
)
from app.reasoning.schemas import ReasoningResult, SolutionStatus, SubQuestionAnswer
from app.reasoning.service import (
    ReasoningService,
    estimate_provider_input_budget,
    parse_reasoning_result,
)
from app.verification.source_catalog import build_source_catalog


def _ctx(cid: str, content: str, *, uncertain: bool = False) -> SharedContext:
    return SharedContext(
        context_id=cid,
        context_type=SharedContextType.PASSAGE,
        content=content,
        is_uncertain=uncertain,
        transcription_status=(
            TranscriptionStatus.UNCERTAIN if uncertain else TranscriptionStatus.TRANSCRIBED
        ),
    )


class _CapturingProvider:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.calls: list = []

    async def reason(self, request) -> ProviderResponse:
        self.calls.append(request)
        return ProviderResponse(
            provider_name="openai",
            model=request.model,
            content=json.dumps(self._payload),
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            latency_ms=10.0,
        )


def _base_payload(**overrides) -> dict:
    data = {
        "interpreted_question": "Test question",
        "reasoning_steps": [],
        "proposed_final_answer": "42",
        "explanation": "Concise explanation.",
        "solution_status": "solved",
    }
    data.update(overrides)
    return data


# 1 & 2. v3 prompt includes ONLY referenced shared contexts
def test_c4_2_v3_prompt_includes_referenced_only() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Why was the seawall built?",
        shared_context_ids=["ctx_1"],
    )
    rc = build_reasoning_context(q, [_ctx("ctx_1", "Storm flooding"), _ctx("ctx_other", "Unrelated")])
    ver, sys_p, user_p = build_reasoning_prompts(
        q, prompt_version=REASONING_PROMPT_VERSION_V3, reasoning_context=rc
    )
    assert ver == "3.0.0"
    assert "Storm flooding" in user_p
    assert "Unrelated" not in user_p
    assert "domain-neutral" in sys_p


# 3. Evidence provenance & transcription statuses preserved
def test_c4_2_evidence_provenance_preserved() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Read the figure.",
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_1",
                evidence_type=EvidenceType.GEOMETRY,
                transcription_status=TranscriptionStatus.VISIBLE,
                description="Triangle ABC",
            )
        ],
    )
    rc = build_reasoning_context(q)
    _, _, user_p = build_reasoning_prompts(
        q, prompt_version=REASONING_PROMPT_VERSION_V3, reasoning_context=rc
    )
    assert '"evidence_id": "ev_1"' in user_p
    assert '"transcription_status": "visible"' in user_p


# 4, 5, 6. Tables, code formatting, and chemical notation preserved
def test_c4_2_tables_code_chemistry_preserved() -> None:
    snippet = "def f(x):\n    return x * 2"
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Analyze table, code, and reaction.",
        tables=[ExtractedTable(title="T", headers=["A", "B"], rows=[["1", "2"]])],
        code_language="python",
        code_snippets=[snippet],
        chemical_expressions=["2H2(g) + O2(g) -> 2H2O(l)"],
    )
    rc = build_reasoning_context(q)
    _, _, user_p = build_reasoning_prompts(
        q, prompt_version=REASONING_PROMPT_VERSION_V3, reasoning_context=rc
    )
    assert '"headers": ["A", "B"]' in user_p
    assert "    return x * 2" in user_p
    assert "2H2(g) + O2(g) -> 2H2O(l)" in user_p


# 7, 8, 9, 10. Multipart independent/dependent subanswers & unresolved prerequisite
def test_c4_2_multipart_subanswer_parsing() -> None:
    raw = json.dumps(
        _base_payload(
            sub_answers=[
                {
                    "sub_question_id": "q1_a",
                    "label": "(a)",
                    "proposed_answer": None,
                    "status": "incomplete",
                    "depends_on": [],
                    "evidence_ids_used": [],
                    "ambiguities": ["Missing mass value"],
                },
                {
                    "sub_question_id": "q1_b",
                    "label": "(b)",
                    "proposed_answer": None,
                    "status": "incomplete",
                    "depends_on": ["q1_a"],
                    "evidence_ids_used": [],
                    "ambiguities": ["Prerequisite (a) unresolved"],
                },
            ]
        )
    )
    parsed = parse_reasoning_result(raw)
    assert len(parsed.sub_answers) == 2
    assert isinstance(parsed.sub_answers[0], SubQuestionAnswer)
    assert parsed.sub_answers[1].depends_on == ["q1_a"]
    assert parsed.sub_answers[1].status == SolutionStatus.INCOMPLETE


# 11. Legacy ReasoningResult parsing unchanged
def test_c4_2_legacy_reasoning_result_backward_compatible() -> None:
    parsed = parse_reasoning_result(json.dumps(_base_payload()))
    assert isinstance(parsed, ReasoningResult)
    assert parsed.sub_answers == []
    assert parsed.evidence_used_ids == []
    assert parsed.shared_context_used_ids == []
    assert parsed.insufficiency_reason is None


# 12 & 13. Hallucinated evidence & shared-context IDs flagged & downgraded
@pytest.mark.asyncio
async def test_c4_2_hallucinated_ids_downgrade_solved_to_ambiguous() -> None:
    provider = _CapturingProvider(
        _base_payload(
            evidence_used_ids=["ev_fake"],
            shared_context_used_ids=["ctx_fake"],
            sub_answers=[
                {
                    "sub_question_id": "q1_a",
                    "label": "(a)",
                    "proposed_answer": "5",
                    "status": "solved",
                    "evidence_ids_used": ["ev_sub_fake"],
                }
            ],
        )
    )
    svc = ReasoningService(
        provider=provider,  # type: ignore[arg-type]
        model_name="gpt-4.1",
        prompt_version=REASONING_PROMPT_VERSION_V3,
    )
    q = ExtractedQuestion(question_id="q1", question_text="Solve.")
    resp = await svc.solve(extraction=q, reasoning_context=build_reasoning_context(q))
    assert resp.solution_status == SolutionStatus.AMBIGUOUS
    assert resp.uncertainty_inherited is True
    joined = " ".join(resp.reasoning.ambiguities)
    assert "ev_fake" in joined and "ctx_fake" in joined and "ev_sub_fake" in joined


# 14, 15, 16, 17, 18. Aggregate input budget (below / at / over -> no provider call)
@pytest.mark.asyncio
async def test_c4_2_aggregate_budget_enforcement() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Solve 2x = 8.")
    rc = build_reasoning_context(q)
    _, sys_p, user_p = build_reasoning_prompts(
        q, prompt_version=REASONING_PROMPT_VERSION_V3, reasoning_context=rc
    )
    exact_bytes, est_toks = estimate_provider_input_budget(
        system_prompt=sys_p,
        user_prompt=user_p,
        response_schema=get_reasoning_response_schema(),
    )
    assert est_toks > 0

    # At limit -> calls provider
    p_at = _CapturingProvider(_base_payload())
    svc_at = ReasoningService(
        provider=p_at,  # type: ignore[arg-type]
        model_name="gpt-4.1",
        prompt_version=REASONING_PROMPT_VERSION_V3,
        max_provider_input_bytes=exact_bytes,
    )
    res_at = await svc_at.solve(extraction=q, reasoning_context=rc)
    assert len(p_at.calls) == 1
    assert res_at.solution_status == SolutionStatus.SOLVED

    # Over limit by 1 byte -> NEVER calls provider, returns explicit insufficiency
    p_over = _CapturingProvider(_base_payload())
    svc_over = ReasoningService(
        provider=p_over,  # type: ignore[arg-type]
        model_name="gpt-4.1",
        prompt_version=REASONING_PROMPT_VERSION_V3,
        max_provider_input_bytes=exact_bytes - 1,
    )
    res_over = await svc_over.solve(extraction=q, reasoning_context=rc)
    assert len(p_over.calls) == 0
    assert res_over.solution_status == SolutionStatus.AMBIGUOUS
    assert res_over.uncertainty_inherited is True
    assert res_over.reasoning.proposed_final_answer is None
    assert res_over.reasoning.insufficiency_reason is not None


# 19, 20, 21. v1 unchanged default, v2 source_catalog intact, v3 opt-in
def test_c4_2_v1_default_v2_source_catalog_v3_opt_in() -> None:
    assert REASONING_PROMPT_VERSION == "1.0.0"
    assert REASONING_PROMPT_VERSION_V2 == "2.0.0"
    assert REASONING_PROMPT_VERSION_V3 == "3.0.0"

    q = ExtractedQuestion(
        question_id="q1",
        question_text="Solve x = 2.",
        question_type=QuestionType.NUMERICAL,
        mathematical_expressions=["x = 2"],
        shared_context_ids=["ctx_1"],
    )
    rc = build_reasoning_context(q, [_ctx("ctx_1", "Do not leak into v1")])

    v1_ver, _, v1_user = build_reasoning_prompts(q, reasoning_context=rc)
    assert v1_ver == "1.0.0"
    assert "Do not leak into v1" not in v1_user

    cat = build_source_catalog(q)
    v2_ver, _, v2_user = build_reasoning_prompts(
        q, prompt_version=REASONING_PROMPT_VERSION_V2, source_catalog=cat, reasoning_context=rc
    )
    assert v2_ver == "2.0.0"
    assert "source_catalog" in v2_user
    assert "Do not leak into v1" not in v2_user


# 22 & 23. Uncertain evidence cannot yield unqualified SOLVED & governance stays REVIEW
@pytest.mark.asyncio
async def test_c4_2_uncertain_evidence_and_governance_preserved() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Read the chart.",
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev_u",
                evidence_type=EvidenceType.CHART,
                transcription_status=TranscriptionStatus.UNCERTAIN,
                is_uncertain=True,
                uncertainty_note="Blurred label",
            )
        ],
    )
    rc = build_reasoning_context(q)
    provider = _CapturingProvider(_base_payload(evidence_used_ids=["ev_u"]))
    svc = ReasoningService(
        provider=provider,  # type: ignore[arg-type]
        model_name="gpt-4.1",
        prompt_version=REASONING_PROMPT_VERSION_V3,
    )
    reas = await svc.solve(extraction=q, reasoning_context=rc)
    assert reas.solution_status == SolutionStatus.AMBIGUOUS
    assert reas.uncertainty_inherited is True

    chk = await RuntimePolicyEngine().evaluate_policy(
        content=reas.reasoning.proposed_final_answer or "",
        context={"extraction": None, "reasoning": reas, "verification": None},
    )
    assert chk.decision in (GovernanceDecision.REVIEW, GovernanceDecision.BLOCK)


def test_c4_2_response_schema_inspection() -> None:
    schema = get_reasoning_response_schema()
    props = schema["properties"]
    for field in (
        "proposed_final_answer",
        "sub_answers",
        "evidence_used_ids",
        "shared_context_used_ids",
        "insufficiency_reason",
    ):
        assert field in props
