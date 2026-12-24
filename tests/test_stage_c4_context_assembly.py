"""Stage C4.1 tests for deterministic reasoning context assembly (18 required cases)."""

import asyncio
import json

import pytest

from app.extraction.rich_schemas import (
    EvidenceType,
    SharedContext,
    SharedContextType,
    StructuredEvidence,
    SubQuestionNode,
    TranscriptionStatus,
)
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    MultiQuestionExtractionResult,
    QuestionType,
)
from app.orchestration.multi_service import MultiQuestionSolveService
from app.providers.base import ProviderResponse
from app.reasoning.context_builder import (
    DEFAULT_MAX_CONTEXT_BYTES,
    build_reasoning_context,
)
from app.reasoning.schemas import (
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.reasoning.service import ReasoningService


def _ctx(cid: str, content: str = "Shared text", *, uncertain: bool = False, note: str | None = None) -> SharedContext:
    return SharedContext(
        context_id=cid,
        context_type=SharedContextType.PASSAGE,
        content=content,
        is_uncertain=uncertain,
        uncertainty_note=note,
        transcription_status=TranscriptionStatus.UNCERTAIN if uncertain else TranscriptionStatus.TRANSCRIBED,
    )


def _img() -> ImageMetadata:
    return ImageMetadata(
        original_format="PNG",
        mime_type="image/png",
        original_width=100,
        original_height=100,
        processed_width=100,
        processed_height=100,
        original_bytes=100,
        processed_bytes=100,
    )


def _ext_usage() -> ExtractionUsageMetadata:
    return ExtractionUsageMetadata(provider="gemini", model="test", prompt_version="2.0.0")


class _StubReasoningProvider:
    async def reason(self, request) -> ProviderResponse:
        return ProviderResponse(
            provider_name="openai",
            model=request.model,
            content=json.dumps(
                {
                    "interpreted_question": "Test question",
                    "reasoning_steps": [],
                    "proposed_final_answer": "42",
                    "explanation": "Derived.",
                    "solution_status": "solved",
                }
            ),
            input_tokens=10,
            output_tokens=10,
            total_tokens=20,
            latency_ms=5.0,
        )


# 1. Single referenced shared context
def test_c4_1_resolve_single_shared_context() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1"])
    rc = build_reasoning_context(q, [_ctx("c1", "Passage 1")])
    assert [c.context_id for c in rc.shared_contexts] == ["c1"]
    assert rc.has_reference_issues is False
    assert rc.is_sufficient is True
    assert rc.requires_conservative_status is False


# 2. Multiple referenced shared contexts
def test_c4_1_resolve_multiple_shared_contexts() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1", "c2"])
    rc = build_reasoning_context(q, [_ctx("c2"), _ctx("c1")])
    assert [c.context_id for c in rc.shared_contexts] == ["c1", "c2"]


# 3. Exclusion of unrelated contexts
def test_c4_1_excludes_unrelated_contexts() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1"])
    rc = build_reasoning_context(q, [_ctx("c1"), _ctx("c_other")])
    assert [c.context_id for c in rc.shared_contexts] == ["c1"]


# 4. Preservation of original context ordering
def test_c4_1_preserves_reference_order_and_deduplicates() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c3", "c1", "c3"])
    rc = build_reasoning_context(q, [_ctx("c1"), _ctx("c2"), _ctx("c3")])
    assert [c.context_id for c in rc.shared_contexts] == ["c3", "c1"]


# 5. Dangling shared-context references
def test_c4_1_dangling_shared_context_ref_flagged() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1", "missing"])
    rc = build_reasoning_context(q, [_ctx("c1")])
    assert rc.missing_shared_context_ids == ("missing",)
    assert rc.has_reference_issues is True
    assert rc.is_sufficient is False
    assert rc.requires_conservative_status is True
    assert rc.has_extraction_uncertainty is False  # distinct from extraction uncertainty


# 6. Empty shared-context references
def test_c4_1_empty_shared_context_refs() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1")
    rc = build_reasoning_context(q, [_ctx("c1")])
    assert rc.shared_contexts == ()
    assert rc.has_reference_issues is False
    assert rc.is_sufficient is True


# 7. Evidence uncertainty propagation
def test_c4_1_evidence_uncertainty_propagates() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Q1",
        evidence_items=[
            StructuredEvidence(
                evidence_id="ev1",
                evidence_type=EvidenceType.CHART,
                is_uncertain=True,
                uncertainty_note="axis cropped",
            )
        ],
    )
    rc = build_reasoning_context(q)
    assert rc.has_extraction_uncertainty is True
    assert rc.requires_conservative_status is True
    assert any("ev1" in r for r in rc.uncertainty_reasons)


# 8. Shared-context uncertainty propagation
def test_c4_1_shared_context_uncertainty_propagates() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1"])
    rc = build_reasoning_context(q, [_ctx("c1", uncertain=True, note="blurry scan")])
    assert rc.has_extraction_uncertainty is True
    assert rc.requires_conservative_status is True
    assert any("c1" in r for r in rc.uncertainty_reasons)


# 9. Subquestion uncertainty propagation
def test_c4_1_subquestion_uncertainty_propagates() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Q1",
        sub_questions=[
            SubQuestionNode(
                sub_question_id="s1",
                label="(a)",
                text="Unclear part",
                is_uncertain=True,
            )
        ],
    )
    rc = build_reasoning_context(q)
    assert rc.has_extraction_uncertainty is True
    assert rc.requires_conservative_status is True
    assert any("s1" in r for r in rc.uncertainty_reasons)


# 10. Existing question-level uncertainty preservation
def test_c4_1_question_level_uncertainty_preserved() -> None:
    q = ExtractedQuestion(
        question_id="q1",
        question_text="Q1",
        has_uncertainty=True,
        uncertainty_summary="Right edge cropped.",
    )
    rc = build_reasoning_context(q)
    assert rc.has_extraction_uncertainty is True
    assert "Right edge cropped." in rc.uncertainty_reasons


# 11. Context below limit
def test_c4_1_context_below_limit() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1"])
    rc = build_reasoning_context(q, [_ctx("c1", "short")], max_context_bytes=DEFAULT_MAX_CONTEXT_BYTES)
    assert rc.exceeds_limit is False
    assert rc.is_sufficient is True
    assert rc.is_truncated is False


# 12. Context exactly at limit
def test_c4_1_context_exactly_at_limit() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1"])
    base = build_reasoning_context(q, [_ctx("c1", "exact size")])
    at_limit = build_reasoning_context(q, [_ctx("c1", "exact size")], max_context_bytes=base.serialized_bytes)
    assert at_limit.exceeds_limit is False
    assert at_limit.is_sufficient is True
    assert at_limit.requires_conservative_status is False


# 13 & 14. Context exceeding limit — NO silent truncation
def test_c4_1_context_exceeding_limit_no_silent_truncation() -> None:
    q = ExtractedQuestion(question_id="q1", question_text="Q1", shared_context_ids=["c1"])
    ctx = _ctx("c1", "A" * 500)
    rc = build_reasoning_context(q, [ctx], max_context_bytes=50)
    assert rc.exceeds_limit is True
    assert rc.is_truncated is False
    assert rc.is_sufficient is False
    assert rc.requires_conservative_status is True
    assert rc.shared_contexts[0].content == "A" * 500  # nothing silently dropped or mutated


# 15. Legacy questions without C3 fields
def test_c4_1_legacy_question_without_c3_fields() -> None:
    q = ExtractedQuestion(
        question_id="q_legacy",
        question_text="Solve 2x = 8.",
        question_type=QuestionType.NUMERICAL,
    )
    rc = build_reasoning_context(q)
    assert rc.shared_contexts == ()
    assert rc.evidence_items == ()
    assert rc.sub_questions == ()
    assert rc.is_sufficient is True
    assert rc.requires_conservative_status is False


# 16 & 17. Multiple questions concurrently without context leakage
@pytest.mark.asyncio
async def test_c4_1_concurrent_multi_question_no_context_leakage() -> None:
    captured: dict[str, tuple[str, ...]] = {}

    class _FakeExtService:
        async def extract_questions(self, *, image_bytes: bytes, extraction_instruction=None, request_id=None):
            return MultiQuestionExtractionResult(
                request_id=request_id or "req-c41",
                status="completed",
                shared_contexts=[_ctx("ctx_a", "Only A"), _ctx("ctx_b", "Only B")],
                questions=[
                    ExtractedQuestion(question_id="q1", question_number="1", question_text="Q1", shared_context_ids=["ctx_a"]),
                    ExtractedQuestion(question_id="q2", question_number="2", question_text="Q2", shared_context_ids=["ctx_b"]),
                ],
                validations={
                    "q1": ExtractionValidationResult(is_valid=True, needs_review=False, status="valid"),
                    "q2": ExtractionValidationResult(is_valid=True, needs_review=False, status="valid"),
                },
                uncertainty=ExtractionUncertaintyInfo(has_uncertainty=False),
                usage=_ext_usage(),
                image=_img(),
            )

    class _RecordingReasoningService:
        def _ensure_provider(self):
            return None

        async def solve(self, *, extraction, request_id=None, solving_instruction=None, explanation_level="standard", reasoning_context=None):
            await asyncio.sleep(0.01)
            assert reasoning_context is not None
            captured[extraction.question_id or ""] = tuple(c.context_id for c in reasoning_context.shared_contexts)
            return ReasoningResponse(
                request_id=request_id or "r",
                solution_status=SolutionStatus.SOLVED,
                reasoning=ReasoningResult(interpreted_question=extraction.question_text, proposed_final_answer="ok"),
                usage=ReasoningUsageMetadata(provider="openai", model="test", prompt_version="1.0.0"),
            )

    svc = MultiQuestionSolveService(
        extraction_service=_FakeExtService(),  # type: ignore[arg-type]
        reasoning_service=_RecordingReasoningService(),  # type: ignore[arg-type]
        max_concurrency=2,
    )
    resp = await svc.solve(image_bytes=b"img", request_id="req-c41")
    assert [q.question_id for q in resp.questions] == ["q1", "q2"]
    assert captured["q1"] == ("ctx_a",)
    assert captured["q2"] == ("ctx_b",)


# 18. Backward-compatible direct ReasoningService.solve() + conservative downgrade
@pytest.mark.asyncio
async def test_c4_1_reasoning_service_backward_compat_and_downgrade() -> None:
    svc = ReasoningService(provider=_StubReasoningProvider(), model_name="gpt-4.1")  # type: ignore[arg-type]
    q = ExtractedQuestion(question_id="q1", question_text="Solve 2x = 8.")

    # Direct call without reasoning_context still works unchanged
    resp_plain = await svc.solve(extraction=q, request_id="r1")
    assert resp_plain.solution_status == SolutionStatus.SOLVED
    assert resp_plain.uncertainty_inherited is False

    # Call with uncertain/insufficient context downgrades SOLVED -> AMBIGUOUS
    ctx = build_reasoning_context(
        ExtractedQuestion(
            question_id="q2",
            question_text="Q2",
            shared_context_ids=["missing_ctx"],
        )
    )
    resp_unc = await svc.solve(extraction=q, request_id="r2", reasoning_context=ctx)
    assert resp_unc.solution_status == SolutionStatus.AMBIGUOUS
    assert resp_unc.uncertainty_inherited is True
    assert any("missing_ctx" in a for a in resp_unc.reasoning.ambiguities)
