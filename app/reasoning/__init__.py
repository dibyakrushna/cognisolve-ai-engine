"""OpenAI structured question reasoning module (Phase 3)."""

from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
    build_reasoning_prompts,
    get_reasoning_response_schema,
)
from app.reasoning.schemas import (
    ModelVerificationHints,
    ReasoningRequest,
    ReasoningResponse,
    ReasoningResult,
    ReasoningStep,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.reasoning.service import ReasoningService, parse_reasoning_result

__all__ = [
    "ModelVerificationHints",
    "REASONING_PROMPT_VERSION",
    "ReasoningRequest",
    "ReasoningResponse",
    "ReasoningResult",
    "ReasoningService",
    "ReasoningStep",
    "ReasoningUsageMetadata",
    "SolutionStatus",
    "build_reasoning_prompts",
    "get_reasoning_response_schema",
    "parse_reasoning_result",
]
