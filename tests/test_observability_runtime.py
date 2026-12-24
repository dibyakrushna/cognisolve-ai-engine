"""Tests for ConfiguredCostTracker, PipelineTelemetry, and optional LangfuseAdapter."""

from app.observability import (
    ConfiguredCostTracker,
    LangfuseAdapter,
    ModelPricing,
    PipelineTelemetry,
    PricingConfig,
    StageTelemetry,
    TokenUsage,
    TraceContext,
)


def test_cost_tracker_returns_estimate_only_when_pricing_and_tokens_known() -> None:
    tracker = ConfiguredCostTracker(
        PricingConfig(
            models={
                "openai:gpt-4.1": ModelPricing(input_per_1m_usd=2.0, output_per_1m_usd=8.0),
            }
        )
    )
    est = tracker.estimate_optional(
        provider="openai",
        model="gpt-4.1",
        input_tokens=1000,
        output_tokens=500,
    )
    assert est is not None
    assert est.input_cost == 0.002
    assert est.output_cost == 0.004
    assert est.total_cost == 0.006

    assert (
        tracker.estimate_optional(
            provider="openai", model="unpriced-model", input_tokens=100, output_tokens=50
        )
        is None
    )
    assert (
        tracker.estimate_optional(
            provider="openai", model="gpt-4.1", input_tokens=None, output_tokens=50
        )
        is None
    )


async def test_langfuse_adapter_disabled_or_missing_creds_is_safe_noop() -> None:
    adapter = LangfuseAdapter(enabled=False)
    assert adapter.is_enabled() is False
    await adapter.record_span(
        context=TraceContext(correlation_id="c1"),
        name="span1",
        usage=TokenUsage(provider="openai", model="gpt-4.1", input_tokens=10, output_tokens=5),
    )

    unconfigured = LangfuseAdapter(enabled=True, public_key=None, secret_key=None)
    assert unconfigured.is_enabled() is False


def test_pipeline_telemetry_model_validates_stage_records() -> None:
    tel = PipelineTelemetry(
        request_id="req-t1",
        correlation_id="req-t1",
        trace_id="trace-1",
        total_latency_ms=150.0,
        stages=[
            StageTelemetry(
                stage="extraction",
                provider="gemini",
                model="gemini-2.5-pro",
                prompt_version="1.0.0",
                latency_ms=80.0,
                input_tokens=120,
                output_tokens=40,
                total_tokens=160,
            )
        ],
        governance_decision="PASS",
        policy_version="1.0.0",
    )
    assert tel.stages[0].total_tokens == 160
    assert tel.governance_decision == "PASS"
