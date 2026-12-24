"""Stage B5.1: Opt-in live OpenAI compatibility harness for reasoning prompt v2.0.0.

Usage (opt-in — makes real billable OpenAI API calls):
    python -m evals.runners.b5_1_live_compat --live

Safety:
- Never modifies the production default prompt version (`1.0.0`).
- Reuses `OpenAIReasoningProvider`, `ReasoningService`, `IsolatedVerificationWorker`,
  and `RuntimePolicyEngine`.
- Never prints API keys, raw question text, or raw model responses.
"""

import argparse
import asyncio
import json
from time import perf_counter
from typing import Any

from app.core.config import get_settings
from app.core.exceptions import AppError
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    QuestionType,
)
from app.governance.engine import RuntimePolicyEngine
from app.orchestration.service import execute_stage3_verification
from app.providers.openai import OpenAIReasoningProvider
from app.reasoning.prompts import REASONING_PROMPT_VERSION_V2
from app.reasoning.service import ReasoningService
from app.verification.worker import IsolatedVerificationWorker


def build_b5_1_cases() -> list[tuple[str, ExtractedQuestion]]:
    """Return the 8 deterministic, non-sensitive validation cases for B5.1."""
    return [
        (
            "01_linear_eq",
            ExtractedQuestion(
                question_id="q1",
                question_text="Solve for x: 3*x - 7 = 14.",
                question_type=QuestionType.NUMERICAL,
                subject="Mathematics",
                mathematical_expressions=["3*x - 7 = 14"],
            ),
        ),
        (
            "02_simultaneous_eq",
            ExtractedQuestion(
                question_id="q2",
                question_text="Find x and y given x + y = 10 and x - y = 2.",
                question_type=QuestionType.NUMERICAL,
                subject="Mathematics",
                mathematical_expressions=["x + y = 10", "x - y = 2"],
            ),
        ),
        (
            "03_quadratic_positive",
            ExtractedQuestion(
                question_id="q3",
                question_text="x is positive and x**2 = 9. Solve for x.",
                question_type=QuestionType.NUMERICAL,
                subject="Mathematics",
                mathematical_expressions=["x**2 = 9"],
            ),
        ),
        (
            "04_rational_excluded",
            ExtractedQuestion(
                question_id="q4",
                question_text="Check whether (t - 2)/(t - 2) = 1 holds at t = 2.",
                question_type=QuestionType.SHORT_ANSWER,
                subject="Mathematics",
                mathematical_expressions=["(t - 2)/(t - 2) = 1"],
            ),
        ),
        (
            "05_arithmetic_progression",
            ExtractedQuestion(
                question_id="q5",
                question_text="Given b - a = c - b, classify the sequence a, b, c.",
                question_type=QuestionType.SHORT_ANSWER,
                subject="Mathematics",
                mathematical_expressions=["b - a = c - b"],
            ),
        ),
        (
            "06_parameterized",
            ExtractedQuestion(
                question_id="q6",
                question_text="Given u + v = 12, find the value of u.",
                question_type=QuestionType.NUMERICAL,
                subject="Mathematics",
                mathematical_expressions=["u + v = 12"],
            ),
        ),
        (
            "07_non_math",
            ExtractedQuestion(
                question_id="q7",
                question_text="Which planet is known as the Red Planet?",
                question_type=QuestionType.SHORT_ANSWER,
                subject="General Knowledge",
                mathematical_expressions=[],
            ),
        ),
        (
            "08_uncertain_extraction",
            ExtractedQuestion(
                question_id="q8",
                question_text="Solve for x: 2*x + [cropped]",
                question_type=QuestionType.NUMERICAL,
                subject="Mathematics",
                mathematical_expressions=["2*x + 1 = 9"],
                has_uncertainty=True,
                uncertainty_summary="Right part of question is cropped.",
            ),
        ),
    ]


def _wrap_extraction(q: ExtractedQuestion, req_id: str) -> ExtractionResponse:
    return ExtractionResponse(
        request_id=req_id,
        status="needs_review" if q.has_uncertainty else "completed",
        extraction=q,
        validation=ExtractionValidationResult(
            is_valid=True,
            needs_review=q.has_uncertainty,
            status="needs_review" if q.has_uncertainty else "valid",
        ),
        uncertainty=ExtractionUncertaintyInfo(
            has_uncertainty=q.has_uncertainty,
            summary=q.uncertainty_summary,
        ),
        usage=ExtractionUsageMetadata(
            provider="fixture", model="fixture", prompt_version="fixture"
        ),
        image=ImageMetadata(
            original_format="PNG",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=100,
            processed_bytes=100,
        ),
    )


async def run_live_validation() -> dict[str, Any]:
    settings = get_settings()
    if not settings.has_openai_key:
        return {"live_executed": False, "reason": "OPENAI_API_KEY is not configured."}

    assert settings.openai_api_key is not None
    provider = OpenAIReasoningProvider(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.openai_model,
        timeout_seconds=min(settings.openai_timeout_seconds, 30.0),
        max_retries=1,
        temperature=0.0,
    )
    reasoning_svc = ReasoningService(
        provider=provider,
        model_name=settings.openai_model,
        prompt_version=REASONING_PROMPT_VERSION_V2,
    )
    worker = IsolatedVerificationWorker(
        timeout_seconds=max(settings.verification_worker_timeout_seconds, 20.0),
        max_concurrency=1,
    )
    engine = RuntimePolicyEngine()

    rows: list[dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_tokens = 0
    latencies: list[float] = []

    try:
        for case_id, q in build_b5_1_cases():
            req_id = f"b51-{case_id}"
            t0 = perf_counter()
            row: dict[str, Any] = {
                "case": case_id,
                "completed": False,
                "ir_present": False,
                "ir_parse_status": None,
                "verifier_status": None,
                "governance_decision": None,
                "error_category": None,
                "latency_ms": None,
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
            }
            try:
                reas = await reasoning_svc.solve(extraction=q, request_id=req_id)
                row["completed"] = True
                row["ir_parse_status"] = reas.ir_parse_status
                row["ir_present"] = reas.reasoning.verification_ir is not None
                row["input_tokens"] = reas.usage.input_tokens
                row["output_tokens"] = reas.usage.output_tokens
                row["total_tokens"] = reas.usage.total_tokens
                if reas.usage.input_tokens is not None:
                    total_in += reas.usage.input_tokens
                if reas.usage.output_tokens is not None:
                    total_out += reas.usage.output_tokens
                if reas.usage.total_tokens is not None:
                    total_tokens += reas.usage.total_tokens

                ext_resp = _wrap_extraction(q, req_id)
                ver, ir_report, _ = await execute_stage3_verification(
                    extraction=ext_resp,
                    reasoning=reas,
                    request_id=req_id,
                    verifier=lambda _r: (_ for _ in ()).throw(RuntimeError("legacy_blocked")),  # type: ignore[arg-type]
                    isolated_worker=worker,
                )
                row["verifier_status"] = ver.status.value
                chk = await engine.evaluate_policy(
                    content=reas.reasoning.proposed_final_answer or "",
                    context={
                        "extraction": ext_resp,
                        "reasoning": reas,
                        "verification": ver,
                        "ir_report": ir_report,
                    },
                )
                row["governance_decision"] = chk.decision.value
            except AppError as exc:
                row["error_category"] = exc.error_code
            except Exception as exc:
                row["error_category"] = f"unexpected:{type(exc).__name__}"
            finally:
                elapsed = round((perf_counter() - t0) * 1000.0, 2)
                row["latency_ms"] = elapsed
                latencies.append(elapsed)
                rows.append(row)
    finally:
        await worker.aclose()
        await provider.close()

    return {
        "live_executed": True,
        "provider": "openai",
        "model": settings.openai_model,
        "prompt_version": REASONING_PROMPT_VERSION_V2,
        "cases_total": len(rows),
        "completed_count": sum(1 for r in rows if r["completed"]),
        "ir_present_count": sum(1 for r in rows if r["ir_present"]),
        "ir_valid_count": sum(1 for r in rows if r["ir_parse_status"] == "valid"),
        "provider_failure_count": sum(1 for r in rows if not r["completed"]),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_tokens": total_tokens,
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B5.1 live OpenAI v2.0.0 compatibility test.")
    parser.add_argument("--live", action="store_true", help="Opt in to live billable OpenAI calls.")
    args = parser.parse_args()
    if not args.live:
        print(json.dumps({"live_executed": False, "reason": "Pass --live to opt in."}))
        return
    report = asyncio.run(run_live_validation())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
