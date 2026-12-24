"""Stage B4 tests: Reasoning prompt v2.0.0, safe IR parsing, catalog isolation, and holdout eval."""

import json
from pathlib import Path

import pytest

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
from app.governance.guardrails import is_verification_applicable
from app.governance.schemas import GovernanceDecision
from app.orchestration.service import execute_stage3_verification
from app.providers.base import ProviderRequest, ProviderResponse, ReasoningProvider
from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
    REASONING_PROMPT_VERSION_V2,
    build_reasoning_prompts,
)
from app.reasoning.schemas import (
    ModelVerificationHints,
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.reasoning.service import (
    MAX_IR_JSON_BYTES,
    ReasoningService,
    parse_reasoning_result_with_ir_status,
)
from app.verification.ir import QuestionVerificationStatus
from app.verification.provenance import verify_ir
from app.verification.schemas import (
    VerificationMethod,
    VerificationResult,
    VerificationStatus,
)
from app.verification.source_catalog import build_source_catalog

_DATASET_DIR = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v2_ir"


class _CapturingReasoningProvider(ReasoningProvider):
    def __init__(self, response_json: str) -> None:
        self._response_json = response_json
        self.requests: list[ProviderRequest] = []

    @property
    def provider_name(self) -> str:
        return "openai"

    async def health_check(self) -> bool:
        return True

    async def close(self) -> None:
        return None

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        return ProviderResponse(
            content=self._response_json,
            provider_name="openai",
            model=request.model,
            input_tokens=100,
            output_tokens=50,
            total_tokens=150,
            latency_ms=10.0,
        )


def _ext_resp(
    *,
    text: str,
    exprs: list[str],
    subject: str = "Mathematics",
    qtype: QuestionType = QuestionType.NUMERICAL,
    has_uncertainty: bool = False,
) -> ExtractionResponse:
    q = ExtractedQuestion(
        question_id="q1",
        question_text=text,
        question_type=qtype,
        subject=subject,
        mathematical_expressions=exprs,
        has_uncertainty=has_uncertainty,
    )
    return ExtractionResponse(
        request_id="req-b4",
        status="needs_review" if has_uncertainty else "completed",
        extraction=q,
        validation=ExtractionValidationResult(
            is_valid=True,
            needs_review=has_uncertainty,
            status="needs_review" if has_uncertainty else "valid",
        ),
        uncertainty=ExtractionUncertaintyInfo(has_uncertainty=has_uncertainty),
        usage=ExtractionUsageMetadata(
            provider="gemini", model="test-model", prompt_version="2.0.0"
        ),
        image=ImageMetadata(
            original_format="PNG",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=1000,
            processed_bytes=1000,
        ),
    )


# ---------------------------------------------------------------------------
# Prompt v2.0.0 & SourceCatalog injection
# ---------------------------------------------------------------------------


def test_prompt_v2_injects_source_catalog_and_keeps_v1_compatible() -> None:
    ext = ExtractedQuestion(
        question_text="Solve for x: 2*x + 1 = 9",
        question_type=QuestionType.NUMERICAL,
        mathematical_expressions=["2*x + 1 = 9"],
    )
    cat = build_source_catalog(ext)

    v1_ver, v1_sys, v1_user = build_reasoning_prompts(ext, prompt_version=REASONING_PROMPT_VERSION)
    assert v1_ver == "1.0.0"
    assert "source_catalog" not in v1_user

    v2_ver, v2_sys, v2_user = build_reasoning_prompts(
        ext, prompt_version=REASONING_PROMPT_VERSION_V2, source_catalog=cat
    )
    assert v2_ver == "2.0.0"
    assert "verification_ir" in v2_sys
    assert "NEVER claim" in v2_sys
    assert "src_expr_0" in v2_user
    assert "src_qt_0" in v2_user


# ---------------------------------------------------------------------------
# Safe IR parsing (valid, missing, malformed, unknown rule, excessive payload)
# ---------------------------------------------------------------------------


def test_parse_reasoning_result_ir_statuses_and_payload_bound() -> None:
    base = {
        "interpreted_question": "Solve 2x=8",
        "proposed_final_answer": "4",
        "solution_status": "solved",
    }

    # 1. Valid IR
    valid_payload = {
        **base,
        "verification_ir": {
            "premises": [
                {
                    "premise_id": "p_1",
                    "relation": {"lhs": "2*x", "op": "=", "rhs": "8"},
                    "source_id": "src_expr_0",
                }
            ],
            "claims": [
                {
                    "kind": "solve_equation",
                    "claim_id": "c_1",
                    "depends_on": ["p_1"],
                    "unknowns": ["x"],
                    "proposed_solution": {"x": "4"},
                }
            ],
            "final_claim_id": "c_1",
        },
    }
    res_ok, status_ok = parse_reasoning_result_with_ir_status(json.dumps(valid_payload))
    assert status_ok == "valid"
    assert res_ok.verification_ir is not None

    # 2. Missing IR
    res_miss, status_miss = parse_reasoning_result_with_ir_status(json.dumps(base))
    assert status_miss == "missing"
    assert res_miss.verification_ir is None

    # 3. Unknown claim type / malformed IR -> cleared safely, never crashes!
    bad_payload = {
        **base,
        "verification_ir": {
            "premises": [],
            "claims": [{"kind": "magic_proof", "claim_id": "c_1", "depends_on": ["p_1"]}],
            "final_claim_id": "c_1",
        },
    }
    res_bad, status_bad = parse_reasoning_result_with_ir_status(json.dumps(bad_payload))
    assert status_bad == "invalid"
    assert res_bad.verification_ir is None

    # 4. Excessive IR payload -> cleared safely as invalid
    huge_payload = {
        **base,
        "verification_ir": {"pad": "x" * (MAX_IR_JSON_BYTES + 100)},
    }
    res_huge, status_huge = parse_reasoning_result_with_ir_status(json.dumps(huge_payload))
    assert status_huge == "invalid"
    assert res_huge.verification_ir is None


@pytest.mark.asyncio
async def test_invalid_ir_parse_status_blocks_legacy_pass_fallback() -> None:
    ext = _ext_resp(text="Solve 2*x = 8", exprs=["2*x = 8"])
    reas = ReasoningResponse(
        request_id="req-inv",
        solution_status=SolutionStatus.SOLVED,
        ir_parse_status="invalid",
        reasoning=ReasoningResult(
            interpreted_question="Solve 2x=8",
            proposed_final_answer="4",
            verification_metadata=ModelVerificationHints(
                suggested_check_type="numeric",
                candidate_expression="8/2",
                proposed_value="4",
            ),
            verification_ir=None,
        ),
        usage=ReasoningUsageMetadata(
            provider="openai", model="gpt-4.1", prompt_version="2.0.0"
        ),
    )
    ver, rep, meta = await execute_stage3_verification(
        extraction=ext,
        reasoning=reas,
        request_id="req-inv",
        verifier=lambda _r: (_ for _ in ()).throw(AssertionError("must not fall back to legacy")),  # type: ignore[arg-type]
    )
    assert ver.status == VerificationStatus.UNVERIFIABLE
    assert rep is None
    assert meta["error_code"] == "invalid_verification_ir"

    engine = RuntimePolicyEngine()
    chk = await engine.evaluate_policy(
        content="4",
        context={"extraction": ext, "reasoning": reas, "verification": ver, "ir_report": None},
    )
    assert chk.decision == GovernanceDecision.REVIEW


@pytest.mark.asyncio
async def test_reasoning_service_v2_builds_isolated_per_question_source_catalog() -> None:
    valid_json = json.dumps(
        {
            "interpreted_question": "Solve x = 1",
            "proposed_final_answer": "1",
            "solution_status": "solved",
            "verification_ir": None,
        }
    )
    provider = _CapturingReasoningProvider(valid_json)
    svc = ReasoningService(
        provider=provider,
        model_name="gpt-4.1",
        prompt_version=REASONING_PROMPT_VERSION_V2,
    )
    q1 = ExtractedQuestion(
        question_id="q1",
        question_text="Question one",
        mathematical_expressions=["a = 1"],
    )
    q2 = ExtractedQuestion(
        question_id="q2",
        question_text="Question two",
        mathematical_expressions=["b = 2"],
    )
    r1 = await svc.solve(extraction=q1, request_id="r1")
    r2 = await svc.solve(extraction=q2, request_id="r2")

    assert r1.usage.prompt_version == "2.0.0"
    assert r1.ir_parse_status == "missing"
    assert "a = 1" in provider.requests[0].prompt
    assert "b = 2" not in provider.requests[0].prompt
    assert "b = 2" in provider.requests[1].prompt
    assert "a = 1" not in provider.requests[1].prompt
    assert r2.usage.prompt_version == "2.0.0"


# ---------------------------------------------------------------------------
# Separated dev, validation, and unseen holdout evaluation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("split_name", ["dev.jsonl", "validation.jsonl", "holdout.jsonl"])
async def test_v2_ir_evaluation_splits_zero_false_verified(split_name: str) -> None:
    path = _DATASET_DIR / split_name
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records, f"{split_name} should not be empty"

    engine = RuntimePolicyEngine()
    false_verified = 0
    for rec in records:
        ext = _ext_resp(
            text=rec["question_text"],
            exprs=rec["expressions"],
            subject=rec["subject"],
            qtype=QuestionType(rec["question_type"]),
            has_uncertainty=bool(rec.get("has_uncertainty", False)),
        )
        cat = build_source_catalog(ext.extraction)
        raw_ir = rec["ir"]
        if raw_ir is not None:
            from app.verification.ir import VerificationIR

            ir_obj = VerificationIR.model_validate(raw_ir)
            ir_report = verify_ir(ir_obj, cat, run_id=rec["id"])
            q_status = ir_report.question_status.value
            ver = VerificationResult(
                request_id=rec["id"],
                status=VerificationStatus(q_status),
                method=VerificationMethod.SYMPY_MULTI_EQUATION,
                reason=ir_report.reason,
                proposed_answer="eval",
                details={
                    "applicable": is_verification_applicable(ext),
                    "target": "eval",
                    "comparison": "symbolic_zero",
                }
                if q_status == "VERIFIED"
                else {"applicable": is_verification_applicable(ext)},
            )
        else:
            ir_report = None
            q_status = "UNVERIFIABLE"
            ver = VerificationResult(
                request_id=rec["id"],
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.NONE,
                reason="No IR.",
                proposed_answer="eval",
                details={"applicable": is_verification_applicable(ext)},
            )

        if q_status == "VERIFIED" and rec["expected_status"] != "VERIFIED":
            false_verified += 1

        reas = ReasoningResponse(
            request_id=rec["id"],
            solution_status=SolutionStatus.SOLVED,
            reasoning=ReasoningResult(
                interpreted_question=rec["question_text"],
                proposed_final_answer="eval",
                verification_ir=ir_obj if raw_ir is not None else None,
            ),
            usage=ReasoningUsageMetadata(
                provider="openai", model="gpt-4.1", prompt_version="2.0.0"
            ),
        )
        chk = await engine.evaluate_policy(
            content="eval",
            context={
                "extraction": ext,
                "reasoning": reas,
                "verification": ver,
                "ir_report": ir_report,
            },
        )
        assert q_status == rec["expected_status"], f"{rec['id']}: {q_status} != {rec['expected_status']}"
        assert chk.decision.value == rec["expected_governance"], (
            f"{rec['id']}: {chk.decision.value} != {rec['expected_governance']}"
        )

    assert false_verified == 0
