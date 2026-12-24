"""Stage C4.1 deterministic reasoning context assembly.

Assembles a bounded, immutable `ReasoningContext` for a single `ExtractedQuestion`:
- Resolves ONLY shared contexts explicitly referenced in `question.shared_context_ids`.
- Never attaches unrelated page contexts from other questions.
- Preserves original ordering, IDs, transcription statuses, and uncertainty metadata.
- Measures serialized UTF-8 byte size deterministically and NEVER silently truncates.
- Keeps extraction uncertainty, dangling references, and payload overflow distinct.

No LLM calls are performed here.
"""

from collections.abc import Sequence
import json

from pydantic import BaseModel, ConfigDict, Field

from app.extraction.rich_schemas import (
    SharedContext,
    StructuredEvidence,
    SubQuestionNode,
    TranscriptionStatus,
)
from app.extraction.schemas import ExtractedQuestion

# 64 KiB UTF-8 accommodates typical passages, tables, code blocks, and diagram
# evidence while bounding memory and downstream prompt sizes. Configurable via
# Settings.reasoning_max_context_bytes (env: REASONING_MAX_CONTEXT_BYTES).
DEFAULT_MAX_CONTEXT_BYTES = 65_536


class ReasoningContext(BaseModel):
    """Immutable, deterministically assembled context accompanying a question."""

    model_config = ConfigDict(frozen=True)

    question_id: str | None = None
    shared_contexts: tuple[SharedContext, ...] = Field(default_factory=tuple)
    evidence_items: tuple[StructuredEvidence, ...] = Field(default_factory=tuple)
    sub_questions: tuple[SubQuestionNode, ...] = Field(default_factory=tuple)
    missing_shared_context_ids: tuple[str, ...] = Field(default_factory=tuple)

    # Distinct deterministic state flags (never conflated with model confidence)
    has_extraction_uncertainty: bool = False
    has_reference_issues: bool = False
    is_truncated: bool = False
    exceeds_limit: bool = False
    is_sufficient: bool = True
    requires_conservative_status: bool = False

    serialized_bytes: int = Field(..., ge=0)
    max_context_bytes: int = Field(..., gt=0)

    uncertainty_reasons: tuple[str, ...] = Field(default_factory=tuple)
    validation_issues: tuple[str, ...] = Field(default_factory=tuple)


def _measure_context_bytes(
    *,
    shared_contexts: Sequence[SharedContext],
    evidence_items: Sequence[StructuredEvidence],
    sub_questions: Sequence[SubQuestionNode],
) -> int:
    """Return exact UTF-8 byte length of canonical compact JSON representation."""
    payload = {
        "shared_contexts": [c.model_dump(mode="json") for c in shared_contexts],
        "evidence_items": [e.model_dump(mode="json") for e in evidence_items],
        "sub_questions": [s.model_dump(mode="json") for s in sub_questions],
    }
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return len(encoded)


def build_reasoning_context(
    question: ExtractedQuestion,
    available_shared_contexts: Sequence[SharedContext] = (),
    *,
    max_context_bytes: int = DEFAULT_MAX_CONTEXT_BYTES,
) -> ReasoningContext:
    """Deterministically assemble a bounded ReasoningContext without mutating inputs."""
    if max_context_bytes <= 0:
        raise ValueError("max_context_bytes must be a positive integer.")

    # Index available page-level shared contexts by context_id (first occurrence wins).
    by_id: dict[str, SharedContext] = {}
    for ctx in available_shared_contexts:
        if ctx.context_id not in by_id:
            by_id[ctx.context_id] = ctx

    resolved_contexts: list[SharedContext] = []
    missing_ids: list[str] = []
    seen_refs: set[str] = set()
    for ref_id in question.shared_context_ids:
        if ref_id in seen_refs:
            continue
        seen_refs.add(ref_id)
        if ref_id in by_id:
            resolved_contexts.append(by_id[ref_id])
        else:
            missing_ids.append(ref_id)

    evidence_items = tuple(question.evidence_items)
    sub_questions = tuple(question.sub_questions)

    uncertainty_reasons: list[str] = []
    validation_issues: list[str] = []

    # 1. Explicit question-level uncertainty
    if (
        question.has_uncertainty
        or question.uncertain_regions
        or question.missing_or_unreadable_regions
    ):
        uncertainty_reasons.append(
            question.uncertainty_summary or "Input extraction reported OCR uncertainty."
        )

    # 2. Referenced shared-context uncertainty
    for ctx in resolved_contexts:
        if ctx.is_uncertain or ctx.transcription_status == TranscriptionStatus.UNCERTAIN:
            note = f": {ctx.uncertainty_note}" if ctx.uncertainty_note else ""
            uncertainty_reasons.append(f"Shared context '{ctx.context_id}' is uncertain{note}.")

    # 3. Evidence-item uncertainty
    for ev in evidence_items:
        if ev.is_uncertain or ev.transcription_status == TranscriptionStatus.UNCERTAIN:
            note = f": {ev.uncertainty_note}" if ev.uncertainty_note else ""
            uncertainty_reasons.append(f"Evidence item '{ev.evidence_id}' is uncertain{note}.")

    # 4. Subquestion uncertainty
    for sub in sub_questions:
        if sub.is_uncertain or sub.source_kind == "uncertain":
            note = f": {sub.uncertainty_note}" if sub.uncertainty_note else ""
            uncertainty_reasons.append(
                f"Subquestion '{sub.sub_question_id}' is uncertain{note}."
            )

    # 5. Dangling references (distinct from extraction uncertainty)
    for mid in missing_ids:
        validation_issues.append(f"Missing referenced shared context ID '{mid}'.")

    # 6. Exact UTF-8 serialized size check (never silently truncate)
    size_bytes = _measure_context_bytes(
        shared_contexts=resolved_contexts,
        evidence_items=evidence_items,
        sub_questions=sub_questions,
    )
    exceeds_limit = size_bytes > max_context_bytes
    if exceeds_limit:
        validation_issues.append(
            f"Assembled reasoning context ({size_bytes} UTF-8 bytes) exceeds "
            f"configured limit ({max_context_bytes} bytes); context marked insufficient "
            "without silent truncation."
        )

    has_ext_unc = bool(uncertainty_reasons)
    has_ref_issues = bool(missing_ids)
    is_sufficient = not exceeds_limit and not has_ref_issues
    requires_conservative = has_ext_unc or has_ref_issues or exceeds_limit

    return ReasoningContext(
        question_id=question.question_id,
        shared_contexts=tuple(resolved_contexts),
        evidence_items=evidence_items,
        sub_questions=sub_questions,
        missing_shared_context_ids=tuple(missing_ids),
        has_extraction_uncertainty=has_ext_unc,
        has_reference_issues=has_ref_issues,
        is_truncated=False,
        exceeds_limit=exceeds_limit,
        is_sufficient=is_sufficient,
        requires_conservative_status=requires_conservative,
        serialized_bytes=size_bytes,
        max_context_bytes=max_context_bytes,
        uncertainty_reasons=tuple(uncertainty_reasons),
        validation_issues=tuple(validation_issues),
    )
