"""Stage C3 typed, backward-compatible rich multimodal extraction contracts.

All model-populated confidence fields are strictly non-authoritative hints and never
authorize verification or governance PASS decisions.
"""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

MAX_SHARED_CONTEXTS = 20
MAX_EVIDENCE_ITEMS = 50
MAX_SUB_QUESTIONS = 30
MAX_RICH_TEXT_CHARS = 16_000
MAX_TABLE_ROWS = 200
MAX_TABLE_COLS = 50


class SharedContextType(str, Enum):
    """Typed categories for source material shared across multiple questions."""

    PASSAGE = "passage"
    INSTRUCTIONS = "instructions"
    TABLE = "table"
    DIAGRAM = "diagram"
    CHART = "chart"
    DATASET = "dataset"
    CODE_BLOCK = "code_block"
    SCIENTIFIC_DESCRIPTION = "scientific_description"
    OTHER = "other"


class EvidenceType(str, Enum):
    """Compact typed taxonomy for visual and structured question evidence."""

    DIAGRAM = "diagram"
    GRAPH = "graph"
    CHART = "chart"
    TABLE = "table"
    GEOMETRY = "geometry"
    IMAGE = "image"
    CODE = "code"
    CHEMISTRY = "chemistry"
    OTHER = "other"


class TranscriptionStatus(str, Enum):
    """Explicit separation between visible/transcribed, inferred, and uncertain content."""

    VISIBLE = "visible"
    TRANSCRIBED = "transcribed"
    INFERRED = "inferred"
    UNCERTAIN = "uncertain"


class SubQuestionRelation(str, Enum):
    """Whether a subquestion is independent or depends on another subquestion."""

    INDEPENDENT = "independent"
    DEPENDENT = "dependent"


class SourceRegion(BaseModel):
    """Optional normalized [0, 1] bounding box metadata when available from extraction."""

    x0: float = Field(..., ge=0.0, le=1.0)
    y0: float = Field(..., ge=0.0, le=1.0)
    x1: float = Field(..., ge=0.0, le=1.0)
    y1: float = Field(..., ge=0.0, le=1.0)
    page: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _validate_bounds(self) -> "SourceRegion":
        if self.x0 >= self.x1:
            raise ValueError("SourceRegion x0 must be strictly less than x1.")
        if self.y0 >= self.y1:
            raise ValueError("SourceRegion y0 must be strictly less than y1.")
        return self


class SharedContext(BaseModel):
    """Source material shared by multiple questions (referenced by ID, not duplicated)."""

    context_id: str = Field(..., min_length=1, max_length=64)
    context_type: SharedContextType
    title: str | None = Field(default=None, max_length=256)
    content: str = Field(default="", max_length=MAX_RICH_TEXT_CHARS)
    language: str | None = Field(
        default=None, max_length=64, description="Optional code or natural language tag."
    )
    structured_data: dict[str, Any] | None = Field(
        default=None, description="Optional structured representation (e.g., table headers/rows)."
    )
    source_region: SourceRegion | None = None
    transcription_status: TranscriptionStatus = TranscriptionStatus.TRANSCRIBED
    extraction_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Non-authoritative confidence hint (never used as verification proof).",
    )
    is_uncertain: bool = False
    uncertainty_note: str | None = Field(default=None, max_length=1024)


class StructuredEvidence(BaseModel):
    """Typed visual or structured evidence linked to a question."""

    evidence_id: str = Field(..., min_length=1, max_length=64)
    evidence_type: EvidenceType
    transcription_status: TranscriptionStatus = TranscriptionStatus.TRANSCRIBED
    description: str = Field(default="", max_length=MAX_RICH_TEXT_CHARS)
    structured_data: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Optional structured payload (axes, units, labels, vertices, plotted values, "
            "chemical formula tokens, etc.). Never fabricate unshown values."
        ),
    )
    source_region: SourceRegion | None = None
    extraction_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Non-authoritative confidence hint (never used as verification proof).",
    )
    is_uncertain: bool = False
    uncertainty_note: str | None = Field(default=None, max_length=1024)


class SubQuestionNode(BaseModel):
    """Single subpart of a multipart question with explicit dependency semantics."""

    sub_question_id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=32, description="Printed label e.g. '(a)', '(i)'.")
    text: str = Field(..., min_length=1, max_length=MAX_RICH_TEXT_CHARS)
    order: int = Field(default=1, ge=1)
    relation: SubQuestionRelation = SubQuestionRelation.INDEPENDENT
    depends_on: list[str] = Field(
        default_factory=list,
        description="Sub-question IDs this subpart explicitly depends on.",
    )
    shared_context_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    is_uncertain: bool = False
    uncertainty_note: str | None = Field(default=None, max_length=1024)
    source_kind: Literal["explicit", "inferred", "uncertain"] = "explicit"
