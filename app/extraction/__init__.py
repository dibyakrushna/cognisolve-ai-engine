"""Gemini multimodal question extraction module (Phase 2)."""

from app.extraction.image_processor import (
    ImageProcessingConfig,
    ProcessedImage,
    detect_signature_format,
    validate_and_preprocess_image,
)
from app.extraction.prompts import (
    EXTRACTION_PROMPT_VERSION,
    build_extraction_prompt,
    get_extraction_response_schema,
)
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractedTable,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationIssue,
    ExtractionValidationResult,
    ImageMetadata,
    MCQOption,
    QuestionType,
    UncertainRegion,
)
from app.extraction.service import ExtractionService
from app.extraction.validator import parse_extracted_question, validate_extraction

__all__ = [
    "EXTRACTION_PROMPT_VERSION",
    "ExtractedQuestion",
    "ExtractedTable",
    "ExtractionResponse",
    "ExtractionService",
    "ExtractionUncertaintyInfo",
    "ExtractionUsageMetadata",
    "ExtractionValidationIssue",
    "ExtractionValidationResult",
    "ImageMetadata",
    "ImageProcessingConfig",
    "MCQOption",
    "ProcessedImage",
    "QuestionType",
    "UncertainRegion",
    "build_extraction_prompt",
    "detect_signature_format",
    "get_extraction_response_schema",
    "parse_extracted_question",
    "validate_and_preprocess_image",
    "validate_extraction",
]
