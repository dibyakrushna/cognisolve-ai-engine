"""Shared extraction service reused by both REST and SSE endpoints."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
import json
from uuid import uuid4

from pydantic import ValidationError

from app.core.exceptions import AppError, ProviderNotConfiguredError, ProviderResponseError
from app.core.logging import get_logger
from app.extraction.image_processor import (
    ImageProcessingConfig,
    validate_and_preprocess_image,
)
from app.extraction.prompts import (
    EXTRACTION_PROMPT_VERSION,
    MULTI_EXTRACTION_PROMPT_VERSION,
    build_extraction_prompt,
    build_multi_extraction_prompt,
    get_extraction_response_schema,
    get_multi_extraction_response_schema,
)
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    MultiQuestionExtractionPayload,
    MultiQuestionExtractionResult,
)
from app.extraction.validator import (
    parse_extracted_question,
    validate_extraction,
    validate_shared_contexts,
)
from app.observability.context import TraceContext, get_correlation_id, trace_scope
from app.observability.metrics import measure_latency
from app.providers.base import VisionExtractionProvider
from app.schemas.streaming import ExtractionStreamEvent, StreamEventName

logger = get_logger(__name__)

DisconnectCheck = Callable[[], Awaitable[bool]]


class ExtractionService:
    """Orchestrates image validation, Gemini extraction, and deterministic validation."""

    def __init__(
        self,
        *,
        provider: VisionExtractionProvider | None,
        model_name: str,
        image_config: ImageProcessingConfig | None = None,
        prompt_version: str = EXTRACTION_PROMPT_VERSION,
        enable_conditional_reextraction: bool = False,
    ) -> None:
        self._provider = provider
        self._model_name = model_name
        self._image_config = image_config or ImageProcessingConfig()
        self._prompt_version = prompt_version
        self._enable_conditional_reextraction = enable_conditional_reextraction

    def _ensure_provider(self) -> VisionExtractionProvider:
        if self._provider is None:
            raise ProviderNotConfiguredError("gemini")
        return self._provider

    @staticmethod
    def _combine_tokens(first: int | None, second: int | None) -> int | None:
        if first is None and second is None:
            return None
        return (first or 0) + (second or 0)

    @staticmethod
    def _parse_multi_payload(raw_content: str) -> MultiQuestionExtractionPayload:
        """Parse multi-question JSON payload (accepting legacy single-question JSON too)."""
        try:
            data = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise ProviderResponseError(
                "gemini", "Gemini extraction output is not valid JSON."
            ) from exc
        if not isinstance(data, dict):
            raise ProviderResponseError(
                "gemini", "Gemini extraction output must be a JSON object."
            )
        try:
            if "questions" in data:
                return MultiQuestionExtractionPayload.model_validate(data)
            # Backward compatibility: wrap legacy single-question JSON payload.
            single = ExtractedQuestion.model_validate(data)
            return MultiQuestionExtractionPayload(
                questions=[single],
                missing_or_unreadable_regions=single.missing_or_unreadable_regions,
                has_uncertainty=single.has_uncertainty,
                uncertainty_summary=single.uncertainty_summary,
            )
        except ValidationError as exc:
            raise ProviderResponseError(
                "gemini", "Gemini multi-question extraction output failed schema validation."
            ) from exc

    async def extract_questions(
        self,
        *,
        image_bytes: bytes,
        extraction_instruction: str | None = None,
        request_id: str | None = None,
    ) -> MultiQuestionExtractionResult:
        """Extract one or more independent questions preserving per-question MCQ options."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        processed = await asyncio.to_thread(
            validate_and_preprocess_image,
            image_bytes,
            self._image_config,
        )
        provider = self._ensure_provider()
        prompt_version, prompt = build_multi_extraction_prompt(
            extraction_instruction=extraction_instruction,
            prompt_version=MULTI_EXTRACTION_PROMPT_VERSION,
        )
        response_schema = get_multi_extraction_response_schema()

        async with measure_latency("gemini_multi_extraction", correlation_id=req_id) as bucket:
            provider_resp = await provider.extract_question(
                image_bytes=processed.data,
                mime_type=processed.metadata.mime_type,
                prompt=prompt,
                metadata={
                    "model": self._model_name,
                    "prompt_version": prompt_version,
                    "response_schema": response_schema,
                },
            )

        payload = self._parse_multi_payload(provider_resp.content)
        shared_ctx_ids, shared_ctx_issues = validate_shared_contexts(payload.shared_contexts)
        any_needs_review = any(
            issue.severity in ("error", "warning") for issue in shared_ctx_issues
        )
        questions: list[ExtractedQuestion] = []
        validations: dict[str, ExtractionValidationResult] = {}
        seen_ids: set[str] = set()

        for idx, q in enumerate(payload.questions, start=1):
            base_id = (q.question_id or "").strip() or (
                f"q{q.question_number.strip()}" if q.question_number else f"q{idx}"
            )
            qid = base_id
            suffix = 2
            while qid in seen_ids:
                qid = f"{base_id}_{suffix}"
                suffix += 1
            seen_ids.add(qid)
            normalized_q = q.model_copy(update={"question_id": qid})
            val = validate_extraction(
                normalized_q,
                available_shared_context_ids=shared_ctx_ids,
            )
            if val.needs_review or not val.is_valid:
                any_needs_review = True
            questions.append(normalized_q)
            validations[qid] = val

        if not questions:
            any_needs_review = True

        page_uncertain = (
            payload.has_uncertainty
            or bool(payload.missing_or_unreadable_regions)
            or any(
                q.has_uncertainty or bool(q.uncertain_regions) or bool(q.missing_or_unreadable_regions)
                for q in questions
            )
        )
        latency_ms = provider_resp.latency_ms
        if latency_ms is None and bucket:
            latency_ms = round(bucket[0].duration_ms, 2)

        usage = ExtractionUsageMetadata(
            provider=provider_resp.provider_name,
            model=provider_resp.model,
            prompt_version=prompt_version,
            input_tokens=provider_resp.input_tokens,
            output_tokens=provider_resp.output_tokens,
            thought_tokens=provider_resp.metadata.get("thought_tokens"),
            cached_tokens=provider_resp.metadata.get("cached_tokens"),
            total_tokens=provider_resp.total_tokens,
            latency_ms=latency_ms,
            retry_count=provider_resp.retry_count,
        )
        uncertainty = ExtractionUncertaintyInfo(
            has_uncertainty=page_uncertain,
            summary=payload.uncertainty_summary,
            missing_or_unreadable_regions=payload.missing_or_unreadable_regions,
            uncertain_regions=[],
        )
        status_val = "needs_review" if (any_needs_review or page_uncertain) else "completed"

        return MultiQuestionExtractionResult(
            request_id=req_id,
            status=status_val,
            questions=questions,
            shared_contexts=payload.shared_contexts,
            validations=validations,
            uncertainty=uncertainty,
            usage=usage,
            image=processed.metadata,
            extraction_instruction=extraction_instruction.strip()
            if extraction_instruction and extraction_instruction.strip()
            else None,
            extraction_metadata={
                "question_count": len(questions),
                "prompt_version": prompt_version,
            },
        )

    async def extract(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
    ) -> ExtractionResponse:
        """Run full extraction pipeline and return a standardized ExtractionResponse."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        final_response: ExtractionResponse | None = None

        async for event in self.stream_extract(
            image_bytes=image_bytes,
            request_id=req_id,
        ):
            if event.event in (StreamEventName.COMPLETED, StreamEventName.NEEDS_REVIEW):
                final_response = ExtractionResponse.model_validate(event.data)
            elif event.event == StreamEventName.ERROR:
                raise RuntimeError(event.data.get("message", "Extraction failed."))

        if final_response is None:
            raise RuntimeError("Extraction stream terminated without a final response.")
        return final_response

    async def _run_provider_extraction(
        self,
        *,
        provider: VisionExtractionProvider,
        image_bytes: bytes,
        mime_type: str,
        reextraction_hint: str | None = None,
    ):
        prompt_version, prompt = build_extraction_prompt(
            prompt_version=self._prompt_version,
            reextraction_hint=reextraction_hint,
        )
        response_schema = get_extraction_response_schema()
        provider_resp = await provider.extract_question(
            image_bytes=image_bytes,
            mime_type=mime_type,
            prompt=prompt,
            metadata={
                "model": self._model_name,
                "prompt_version": prompt_version,
                "response_schema": response_schema,
            },
        )
        extracted = parse_extracted_question(provider_resp.content)
        return provider_resp, extracted, prompt_version

    async def _execute_with_optional_reextraction(
        self,
        *,
        provider: VisionExtractionProvider,
        processed_bytes: bytes,
        mime_type: str,
    ):
        provider_resp, extracted, prompt_version = await self._run_provider_extraction(
            provider=provider,
            image_bytes=processed_bytes,
            mime_type=mime_type,
        )
        validation = validate_extraction(extracted)
        reextraction_attempted = False

        input_tokens = provider_resp.input_tokens
        output_tokens = provider_resp.output_tokens
        total_tokens = provider_resp.total_tokens
        retry_count = provider_resp.retry_count
        latency_ms = provider_resp.latency_ms

        if self._enable_conditional_reextraction and not validation.is_valid:
            reextraction_attempted = True
            hint = "; ".join(issue.message for issue in validation.issues[:3])
            retry_resp, retry_extracted, _ = await self._run_provider_extraction(
                provider=provider,
                image_bytes=processed_bytes,
                mime_type=mime_type,
                reextraction_hint=hint,
            )
            extracted = retry_extracted
            validation = validate_extraction(extracted)
            input_tokens = self._combine_tokens(input_tokens, retry_resp.input_tokens)
            output_tokens = self._combine_tokens(output_tokens, retry_resp.output_tokens)
            total_tokens = self._combine_tokens(total_tokens, retry_resp.total_tokens)
            retry_count += retry_resp.retry_count + 1
            if latency_ms is not None or retry_resp.latency_ms is not None:
                latency_ms = round((latency_ms or 0.0) + (retry_resp.latency_ms or 0.0), 2)

        usage = ExtractionUsageMetadata(
            provider=provider_resp.provider_name,
            model=provider_resp.model,
            prompt_version=prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thought_tokens=provider_resp.metadata.get("thought_tokens"),
            cached_tokens=provider_resp.metadata.get("cached_tokens"),
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            retry_count=retry_count,
        )
        return extracted, validation, usage, reextraction_attempted

    async def stream_extract(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
        is_disconnected: DisconnectCheck | None = None,
        raise_on_error: bool = True,
    ) -> AsyncIterator[ExtractionStreamEvent]:
        """Yield deterministic SSE lifecycle events for the extraction pipeline."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        trace_ctx = TraceContext(correlation_id=req_id, operation_name="extraction")

        async def _cancelled() -> bool:
            if is_disconnected is None:
                return False
            return await is_disconnected()

        def _event(name: StreamEventName, data: dict) -> ExtractionStreamEvent:
            return ExtractionStreamEvent(event=name, request_id=req_id, data=data)

        with trace_scope(trace_ctx):
            yield _event(
                StreamEventName.STARTED,
                {"stage": "started", "prompt_version": self._prompt_version},
            )

            try:
                if await _cancelled():
                    yield _event(
                        StreamEventName.CANCELLED,
                        {"reason": "Client disconnected before image processing."},
                    )
                    return

                yield _event(
                    StreamEventName.PROCESSING,
                    {"stage": "image_validation_and_preprocessing"},
                )
                processed = await asyncio.to_thread(
                    validate_and_preprocess_image,
                    image_bytes,
                    self._image_config,
                )

                if await _cancelled():
                    yield _event(
                        StreamEventName.CANCELLED,
                        {"reason": "Client disconnected before provider extraction."},
                    )
                    return

                provider = self._ensure_provider()
                yield _event(
                    StreamEventName.EXTRACTION_STARTED,
                    {
                        "provider": provider.provider_name,
                        "model": self._model_name,
                        "image": processed.metadata.model_dump(mode="json"),
                    },
                )

                async with measure_latency("gemini_extraction", correlation_id=req_id) as bucket:
                    (
                        extracted,
                        validation,
                        usage,
                        reextraction_attempted,
                    ) = await self._execute_with_optional_reextraction(
                        provider=provider,
                        processed_bytes=processed.data,
                        mime_type=processed.metadata.mime_type,
                    )

                if usage.latency_ms is None and bucket:
                    usage = usage.model_copy(update={"latency_ms": round(bucket[0].duration_ms, 2)})

                if await _cancelled():
                    yield _event(
                        StreamEventName.CANCELLED,
                        {"reason": "Client disconnected after provider extraction."},
                    )
                    return

                # Emit complete structured extraction payload (never partial JSON).
                yield _event(
                    StreamEventName.EXTRACTION_COMPLETED,
                    {
                        "extraction": extracted.model_dump(mode="json"),
                        "usage": usage.model_dump(mode="json"),
                        "reextraction_attempted": reextraction_attempted,
                    },
                )

                yield _event(
                    StreamEventName.VALIDATION_COMPLETED,
                    {"validation": validation.model_dump(mode="json")},
                )

                uncertainty = ExtractionUncertaintyInfo(
                    has_uncertainty=(
                        extracted.has_uncertainty
                        or bool(extracted.uncertain_regions)
                        or bool(extracted.missing_or_unreadable_regions)
                    ),
                    summary=extracted.uncertainty_summary,
                    missing_or_unreadable_regions=extracted.missing_or_unreadable_regions,
                    uncertain_regions=extracted.uncertain_regions,
                )

                terminal_status = "needs_review" if validation.needs_review else "completed"
                response_payload = ExtractionResponse(
                    request_id=req_id,
                    status=terminal_status,
                    extraction=extracted,
                    validation=validation,
                    uncertainty=uncertainty,
                    usage=usage,
                    image=processed.metadata,
                    reextraction_attempted=reextraction_attempted,
                )

                terminal_event = (
                    StreamEventName.NEEDS_REVIEW
                    if validation.needs_review
                    else StreamEventName.COMPLETED
                )
                yield _event(terminal_event, response_payload.model_dump(mode="json"))

            except asyncio.CancelledError:
                yield _event(
                    StreamEventName.CANCELLED,
                    {"reason": "Extraction task was cancelled."},
                )
                if raise_on_error:
                    raise
            except AppError as exc:
                logger.warning(
                    "Extraction failed with application error",
                    extra={
                        "request_id": req_id,
                        "error_code": exc.error_code,
                        "status_code": exc.status_code,
                    },
                )
                if raise_on_error:
                    raise
                yield _event(
                    StreamEventName.ERROR,
                    {
                        "error_code": exc.error_code,
                        "message": exc.message,
                        "status_code": exc.status_code,
                    },
                )
            except Exception:
                logger.exception("Unexpected extraction error", extra={"request_id": req_id})
                if raise_on_error:
                    raise
                yield _event(
                    StreamEventName.ERROR,
                    {
                        "error_code": "INTERNAL_ERROR",
                        "message": "An unexpected error occurred during extraction.",
                        "status_code": 500,
                    },
                )
