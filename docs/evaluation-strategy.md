# Evaluation Strategy — Cognisolve AI Engine

Evaluation is a first-class architectural component in `cognisolve-ai-engine` and remains independent from governance policy enforcement.

## Status

- **Completed (Phase 1):** Pydantic schemas (`EvaluationConfig`, `DatasetSample`, `MetricResult`, `EvaluationResult`, `RegressionSummary`) and abstract interfaces (`Metric`, `Evaluator`, `DatasetLoader`, `RegressionEvaluator`, `DeepEvalAdapterHook`).
- **Planned (Phase 2+):** Concrete metrics, ground-truth datasets, CLI/CI regression runner, and optional DeepEval integration.

## Evaluation Modes

1. **Offline Evaluation:** Run against curated ground-truth datasets to measure quality before releasing prompt, model, or verification changes.
2. **Runtime Evaluation:** Lightweight checks executed during live pipeline requests without blocking or bypassing governance.

## Planned Metric Categories

| Category | Kind | Examples |
| --- | --- | --- |
| OCR / Extraction accuracy | Deterministic | Exact/normalized token match, math symbol preservation, MCQ option completeness |
| Mathematical expression accuracy | Deterministic | SymPy equivalence checking, sign/fraction/exponent fidelity |
| Answer correctness | Deterministic | Ground-truth MCQ/numeric/symbolic match |
| Explanation & reasoning quality | LLM-based (optional) | Step coherence, faithfulness to extracted question, clarity |

## Principles

- Keep metrics provider-independent and normalized to `[0.0, 1.0]`.
- Every significant prompt or model change **must** be evaluated against a regression dataset.
- Do not treat model-generated confidence as proof of correctness.
- Store ground-truth datasets as versioned fixtures/files; do **not** introduce a database solely for evaluation.
- DeepEval integration stays isolated behind `DeepEvalAdapterHook`.
