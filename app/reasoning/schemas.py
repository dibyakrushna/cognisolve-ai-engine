"""Pydantic v2 schemas for structured reasoning (separate from extraction & verification)."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from app.extraction.schemas import ExtractedQuestion
from app.schemas.classification import QuestionClassification
from app.verification.ir import VerificationIR


class SolutionStatus(str, Enum):
    """Reasoning outcome status (never implies deterministic mathematical verification)."""

    SOLVED = "solved"
    AMBIGUOUS = "ambiguous"
    INCOMPLETE = "incomplete"
    UNSOLVABLE = "unsolvable"


MAX_SUB_ANSWERS = 30
MAX_USED_IDS = 50


class SubQuestionAnswer(BaseModel):
    """Structured per-subpart answer proposal for multipart questions (Stage C4.2).

    Model-generated subanswers and evidence IDs are proposals, never verified proof.
    """

    sub_question_id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(..., min_length=1, max_length=32)
    proposed_answer: str | None = Field(default=None, max_length=4_000)
    status: SolutionStatus = SolutionStatus.SOLVED
    depends_on: list[str] = Field(default_factory=list, max_length=MAX_SUB_ANSWERS)
    evidence_ids_used: list[str] = Field(default_factory=list, max_length=MAX_USED_IDS)
    ambiguities: list[str] = Field(default_factory=list, max_length=20)


class ReasoningStep(BaseModel):
    """Single concise step in the structured solution trace."""

    step_number: int = Field(..., ge=1)
    title: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)
    expression: str | None = None


class ModelVerificationHints(BaseModel):
    """Optional non-authoritative metadata produced by the LLM for future SymPy checking.

    Never treated as proof of correctness or as deterministic verification.
    """

    candidate_equation: str | None = None
    candidate_expression: str | None = None
    equations: list[str] = Field(
        default_factory=list,
        description="Structured list of independent equations/constraints (never ';'-joined).",
    )
    substitutions: dict[str, str] = Field(
        default_factory=dict,
        description="Optional variable-to-value substitutions to check against equations.",
    )
    target_expression: str | None = Field(
        default=None,
        description="Optional expression to evaluate under the equation constraints.",
    )
    sequence_terms: list[str] = Field(
        default_factory=list,
        description="Ordered sequence terms for progression classification checks.",
    )
    positive_symbols: list[str] = Field(
        default_factory=list,
        description="Symbols explicitly constrained to be strictly positive.",
    )
    variable: str | None = None
    proposed_value: str | None = None
    suggested_check_type: Literal[
        "equivalence", "substitution", "numeric", "multi_equation", "progression", "none"
    ] = "none"
    notes: str | None = None


class ReasoningResult(BaseModel):
    """Structured output contract requested from the reasoning LLM (single call)."""

    interpreted_question: str = Field(
        ..., min_length=1, description="Restated question preserving original mathematical meaning."
    )
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    proposed_final_answer: str | None = Field(
        default=None, description="Proposed final answer; null if ambiguous/incomplete/unsolvable."
    )
    selected_mcq_option: str | None = Field(
        default=None, description="Proposed MCQ label if applicable; null otherwise."
    )
    explanation: str = Field(
        default="", description="Clear concise explanation separate from proposed_final_answer."
    )
    assumptions: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    solution_status: SolutionStatus = SolutionStatus.SOLVED
    verification_metadata: ModelVerificationHints = Field(default_factory=ModelVerificationHints)
    verification_ir: VerificationIR | None = Field(
        default=None,
        description="Optional untrusted typed VerificationIR for Stage B2/B3 deterministic checking.",
    )
    classification: QuestionClassification | None = Field(
        default=None,
        description=(
            "Optional non-authoritative Stage C2 domain/task-intent classification proposal."
        ),
    )
    sub_answers: list[SubQuestionAnswer] = Field(
        default_factory=list,
        max_length=MAX_SUB_ANSWERS,
        description="Optional per-subpart answers for multipart questions (Stage C4.2).",
    )
    evidence_used_ids: list[str] = Field(
        default_factory=list,
        max_length=MAX_USED_IDS,
        description="Non-authoritative list of evidence IDs the model reports using.",
    )
    shared_context_used_ids: list[str] = Field(
        default_factory=list,
        max_length=MAX_USED_IDS,
        description="Non-authoritative list of shared context IDs the model reports using.",
    )
    insufficiency_reason: str | None = Field(
        default=None,
        max_length=2_000,
        description="Explicit reason when evidence/context is insufficient to answer reliably.",
    )


class ReasoningUsageMetadata(BaseModel):
    """Provider-reported usage metadata (null when unavailable; never fabricated)."""

    provider: str
    model: str
    prompt_version: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)


class ReasoningRequest(BaseModel):
    """Independent API request contract for POST /api/v1/reasoning."""

    extraction: ExtractedQuestion
    request_id: str | None = None


class ReasoningResponse(BaseModel):
    """Standardized reasoning response explicitly marking output as not deterministically verified."""

    request_id: str
    solution_status: SolutionStatus
    deterministic_verified: Literal[False] = False
    verification_status: Literal["not_verified"] = "not_verified"
    ir_parse_status: Literal["valid", "missing", "invalid"] | None = None
    reasoning: ReasoningResult
    uncertainty_inherited: bool = False
    usage: ReasoningUsageMetadata
