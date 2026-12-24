"""Pydantic v2 contracts for independent deterministic mathematical verification."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class VerificationStatus(str, Enum):
    """Authoritative deterministic verification outcome."""

    VERIFIED = "VERIFIED"
    INCORRECT = "INCORRECT"
    UNVERIFIABLE = "UNVERIFIABLE"


class VerificationMethod(str, Enum):
    """Deterministic method used to check a mathematical claim."""

    SYMPY_EQUIVALENCE = "sympy_equivalence"
    SYMPY_SUBSTITUTION = "sympy_equation_substitution"
    SYMPY_NUMERIC = "sympy_numeric_comparison"
    SYMPY_MULTI_EQUATION = "sympy_multi_equation"
    SYMPY_PROGRESSION = "sympy_progression"
    NONE = "none"


class VerificationRequest(BaseModel):
    """Independent request contract for POST /api/v1/verify."""

    check_type: Literal["equivalence", "substitution", "numeric", "multi_equation", "progression"]
    expression: str | None = Field(
        default=None, description="Reference expression (for equivalence or numeric checks)."
    )
    equation: str | None = Field(
        default=None, description="Single-equality equation like '2*x - 5 = 11' (for substitution)."
    )
    equations: list[str] = Field(
        default_factory=list,
        description="Structured list of independent equations/constraints (for multi_equation).",
    )
    sequence_terms: list[str] = Field(
        default_factory=list,
        description="Ordered sequence terms for progression classification checks.",
    )
    positive_symbols: list[str] = Field(
        default_factory=list,
        description="Symbols explicitly constrained to be strictly positive.",
    )
    substitutions: dict[str, str] = Field(
        default_factory=dict,
        description="Optional variable-to-value substitutions checked against all equations.",
    )
    target_expression: str | None = Field(
        default=None,
        description="Optional expression to evaluate under the equation constraints.",
    )
    variable: str | None = Field(
        default=None, description="Variable name to substitute (e.g., 'x')."
    )
    proposed_answer: str = Field(..., min_length=1, description="Proposed answer to check.")
    tolerance: float = Field(default=1e-6, gt=0.0, le=1e-1)
    request_id: str | None = None


class VerificationResult(BaseModel):
    """Structured result emitted by the deterministic SymPy verifier."""

    request_id: str | None = None
    status: VerificationStatus
    method: VerificationMethod = VerificationMethod.NONE
    reason: str
    expression: str | None = None
    proposed_answer: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
