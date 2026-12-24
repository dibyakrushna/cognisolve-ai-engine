"""Backward-compatible typed classification contract (Stage C2).

Separates three distinct concepts:
1. Domain (what subject area the question belongs to).
2. Task intent (what cognitive operation the question asks for).
3. Verification applicability (whether deterministic SymPy verification applies).

Trust boundary:
- Model-generated `QuestionClassification` objects are proposals, NEVER authoritative truth.
- Governance policy independently evaluates deterministic math/quantitative evidence and
  never allows a model classification to bypass required mathematical verification.
"""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class QuestionDomain(str, Enum):
    """High-level subject domain of a question."""

    MATHEMATICS = "mathematics"
    ARITHMETIC_QUANTITATIVE = "arithmetic_quantitative"
    PHYSICS = "physics"
    CHEMISTRY = "chemistry"
    BIOLOGY = "biology"
    COMPUTER_SCIENCE = "computer_science"
    LOGIC_ANALYTICAL = "logic_analytical"
    LANGUAGE_COMPREHENSION = "language_comprehension"
    GENERAL_KNOWLEDGE = "general_knowledge"
    DIAGRAM_GRAPH_IMAGE = "diagram_graph_image"
    MIXED_DOMAIN = "mixed_domain"
    UNKNOWN = "unknown"


class TaskIntent(str, Enum):
    """Cognitive or analytical task requested by a question."""

    EQUATION_SOLVING = "equation_solving"
    NUMERICAL_CALCULATION = "numerical_calculation"
    QUANTITATIVE_WORD_PROBLEM = "quantitative_word_problem"
    CONCEPTUAL_EXPLANATION = "conceptual_explanation"
    SCIENTIFIC_MODELING = "scientific_modeling"
    CODE_TRACE = "code_trace"
    CODE_REASONING = "code_reasoning"
    LOGIC_PROBLEM = "logic_problem"
    READING_COMPREHENSION = "reading_comprehension"
    FACTUAL_QUESTION = "factual_question"
    DIAGRAM_INTERPRETATION = "diagram_interpretation"
    TABLE_INTERPRETATION = "table_interpretation"
    MULTI_PART = "multi_part"
    PROOF = "proof"
    UNKNOWN = "unknown"


class VerificationApplicability(str, Enum):
    """Whether deterministic mathematical verification applies to a question."""

    REQUIRED = "required"
    PARTIALLY_APPLICABLE = "partially_applicable"
    NOT_APPLICABLE = "not_applicable"
    UNCERTAIN = "uncertain"


class QuestionClassification(BaseModel):
    """Typed, non-authoritative classification proposal attached to extraction/reasoning."""

    primary_domain: QuestionDomain = QuestionDomain.UNKNOWN
    secondary_domains: list[QuestionDomain] = Field(
        default_factory=list,
        description="Additional domains for mixed-domain or cross-disciplinary questions.",
    )
    task_intents: list[TaskIntent] = Field(
        default_factory=list,
        description="One or more requested task intents (supports multi-part questions).",
    )
    proposed_applicability: VerificationApplicability = Field(
        default=VerificationApplicability.UNCERTAIN,
        description="Non-authoritative applicability proposal; never overrides policy checks.",
    )
    source: Literal["extraction", "reasoning", "deterministic_policy", "unknown"] = "unknown"
    is_uncertain: bool = Field(
        default=False,
        description="True when domain, task intent, or applicability is ambiguous.",
    )
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional non-authoritative confidence hint (never authorizes PASS).",
    )
    reason: str | None = Field(
        default=None,
        description="Brief explanation of why this classification was proposed.",
    )
