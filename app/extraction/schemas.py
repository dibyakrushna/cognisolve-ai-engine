"""Pydantic v2 schemas for structured multimodal question extraction."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from app.extraction.rich_schemas import (
    SharedContext,
    StructuredEvidence,
    SubQuestionNode,
)
from app.schemas.classification import QuestionClassification


class QuestionType(str, Enum):
    """Supported extracted question categories."""

    MCQ = "mcq"
    NUMERICAL = "numerical"
    SHORT_ANSWER = "short_answer"
    LONG_ANSWER = "long_answer"
    PROOF = "proof"
    DIAGRAM_BASED = "diagram_based"
    TABLE_BASED = "table_based"
    UNKNOWN = "unknown"


class MCQOption(BaseModel):
    """Single multiple-choice option as transcribed from the screenshot."""

    label: str = Field(..., min_length=1, description="Option label, e.g. A, B, C, D or 1, 2.")
    text: str = Field(default="", description="Exact option text; empty if unreadable.")
    is_uncertain: bool = Field(
        default=False, description="True if any character or symbol in this option is uncertain."
    )


class ExtractedTable(BaseModel):
    """Structured table extracted when present in the screenshot."""

    title: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    caption: str | None = None


class UncertainRegion(BaseModel):
    """Explicit description of a blurry, cropped, occluded, or ambiguous region."""

    region: str = Field(..., min_length=1, description="Location or element name.")
    reason: str = Field(..., min_length=1, description="Why transcription is uncertain.")
    raw_hint: str | None = Field(
        default=None, description="Optional partial transcription if safely readable."
    )


class ExtractedQuestion(BaseModel):
    """Structured extraction contract returned by Gemini (never solves the question)."""

    question_id: str | None = Field(
        default=None,
        description="Stable per-question identifier assigned during multi-question extraction.",
    )
    question_number: str | None = Field(
        default=None,
        description="Original printed question number (e.g., '10', '12a') if present.",
    )
    question_text: str = Field(
        default="", description="Complete transcribed question text preserving exact notation."
    )
    question_type: QuestionType = QuestionType.UNKNOWN
    subject: str | None = Field(
        default=None, description="Subject if clearly identifiable; null otherwise."
    )
    mcq_options: list[MCQOption] = Field(
        default_factory=list, description="Extracted MCQ options belonging ONLY to this question."
    )
    mathematical_expressions: list[str] = Field(
        default_factory=list,
        description="Mathematical expressions extracted verbatim/LaTeX preserving signs and scripts.",
    )
    tables: list[ExtractedTable] = Field(default_factory=list)
    diagram_descriptions: list[str] = Field(default_factory=list)
    missing_or_unreadable_regions: list[str] = Field(default_factory=list)
    uncertain_regions: list[UncertainRegion] = Field(default_factory=list)
    has_uncertainty: bool = False
    uncertainty_summary: str | None = None
    extraction_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional non-authoritative model-reported confidence hint.",
    )
    classification: QuestionClassification | None = Field(
        default=None,
        description=(
            "Optional non-authoritative Stage C2 domain/task-intent classification proposal."
        ),
    )
    shared_context_ids: list[str] = Field(
        default_factory=list,
        description="IDs of shared contexts referenced by this question (avoid duplicating text).",
    )
    evidence_items: list[StructuredEvidence] = Field(
        default_factory=list,
        description="Typed visual or structured evidence items attached to this question.",
    )
    sub_questions: list[SubQuestionNode] = Field(
        default_factory=list,
        description="Structured multipart subquestions preserving order and dependencies.",
    )
    code_language: str | None = Field(
        default=None,
        description="Programming language identifier when code snippets are present.",
    )
    code_snippets: list[str] = Field(
        default_factory=list,
        description="Verbatim code snippets preserving indentation and punctuation.",
    )
    chemical_expressions: list[str] = Field(
        default_factory=list,
        description="Chemical formulas, charges, states, and reaction equations preserved verbatim.",
    )


class ExtractionValidationIssue(BaseModel):
    """Single deterministic validation issue detected on an ExtractedQuestion."""

    code: str = Field(..., min_length=1)
    severity: Literal["info", "warning", "error"]
    field: str | None = None
    message: str


class ExtractionValidationResult(BaseModel):
    """Outcome of deterministic extraction validation."""

    is_valid: bool
    needs_review: bool
    status: Literal["valid", "needs_review", "invalid"]
    issues: list[ExtractionValidationIssue] = Field(default_factory=list)


class ExtractionUncertaintyInfo(BaseModel):
    """Consolidated uncertainty summary exposed at top level of ExtractionResponse."""

    has_uncertainty: bool
    summary: str | None = None
    missing_or_unreadable_regions: list[str] = Field(default_factory=list)
    uncertain_regions: list[UncertainRegion] = Field(default_factory=list)


class ExtractionUsageMetadata(BaseModel):
    """Provider-reported usage metadata (null when unavailable; never fabricated).

    Note: Gemini `total_tokens` may exceed `input_tokens + output_tokens` because
    Google includes internal reasoning (`thought_tokens`) and/or `cached_tokens`
    in `total_token_count`. Do not silently overwrite provider-reported totals.
    """

    provider: str
    model: str
    prompt_version: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    thought_tokens: int | None = Field(default=None, ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)


class ImageMetadata(BaseModel):
    """Safe non-sensitive image metadata recorded during validation and preprocessing."""

    original_format: str
    mime_type: str
    original_width: int = Field(..., ge=1)
    original_height: int = Field(..., ge=1)
    processed_width: int = Field(..., ge=1)
    processed_height: int = Field(..., ge=1)
    original_bytes: int = Field(..., ge=1)
    processed_bytes: int = Field(..., ge=1)
    was_resized: bool = False


class ExtractionResponse(BaseModel):
    """Standardized extraction response shared by REST and SSE terminal events."""

    request_id: str
    status: Literal["completed", "needs_review"]
    extraction: ExtractedQuestion
    validation: ExtractionValidationResult
    uncertainty: ExtractionUncertaintyInfo
    usage: ExtractionUsageMetadata
    image: ImageMetadata
    reextraction_attempted: bool = False


class MultiQuestionExtractionPayload(BaseModel):
    """Structured multi-question payload returned by Gemini v2/v3 extraction prompt."""

    questions: list[ExtractedQuestion] = Field(
        default_factory=list,
        description="Independent extracted questions in original visual reading order.",
    )
    shared_contexts: list[SharedContext] = Field(
        default_factory=list,
        description="Shared passages, instructions, tables, diagrams, or datasets referenced by ID.",
    )
    missing_or_unreadable_regions: list[str] = Field(default_factory=list)
    has_uncertainty: bool = False
    uncertainty_summary: str | None = None


class MultiQuestionExtractionResult(BaseModel):
    """Validated multi-question extraction output with per-question validation."""

    request_id: str
    status: Literal["completed", "needs_review"]
    questions: list[ExtractedQuestion] = Field(default_factory=list)
    shared_contexts: list[SharedContext] = Field(default_factory=list)
    validations: dict[str, ExtractionValidationResult] = Field(default_factory=dict)
    uncertainty: ExtractionUncertaintyInfo
    usage: ExtractionUsageMetadata
    image: ImageMetadata
    extraction_instruction: str | None = None
    extraction_metadata: dict[str, object] = Field(default_factory=dict)
