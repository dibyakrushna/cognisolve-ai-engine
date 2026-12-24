# Evaluation Strategy — Cognisolve AI Engine

Evaluation is a first-class architectural component in `cognisolve-ai-engine` and remains independent from governance policy enforcement.

## Status

- **Completed (Phase 1):** Pydantic contracts (`EvaluationConfig`, `DatasetSample`, `MetricResult`, `EvaluationResult`, `RegressionSummary`) and abstract interfaces (`Metric`, `Evaluator`, `DatasetLoader`, `RegressionEvaluator`, `DeepEvalAdapterHook`).
- **Completed (Early Phase 5 Foundation):** Deterministic extraction evaluation harness under `evals/` with versioned JSONL dataset schemas, text/math/MCQ/structural/operational/streaming metrics, regression comparison runner, timestamped JSON reports, and CLI runner (`python -m app.evaluation.runner`).
- **Planned (Roadmap Alignment):**
  - **Phase 3:** OpenAI reasoning and deterministic SymPy verification.
  - **Phase 5:** Real screenshot fixtures, answer-correctness evaluation, optional DeepEval LLM-based metrics, live governance policy engines, and optional Langfuse tracing exporters.

## Dataset Format (`evals/datasets/v1/*.jsonl`)

Each line is a validated, **immutable** (`frozen=True`) JSONL record:

| Field | Type | Description |
| --- | --- | --- |
| `test_id` | `str` | Unique stable test identifier |
| `image_path` | `str` | Relative path to screenshot fixture |
| `image_checksum` | `str` | SHA-256 hex digest (verified via `--verify-checksums`) |
| `category` | enum | `mathematics`, `mcq`, `science`, `reasoning`, `general_knowledge`, `difficult_images` |
| `difficulty` | enum | `easy`, `medium`, `hard` |
| `split` | enum | `train`, `dev`, `test` |
| `ground_truth` | `ImmutableGroundTruth` | Frozen `ExtractedQuestion` (never mutated during evaluation) |
| `tags` | `list[str]` | Optional labels |

Datasets included in `v1`: `mathematics.jsonl`, `mcq.jsonl`, `science.jsonl`, `reasoning.jsonl`, `difficult_images.jsonl`.

## Deterministic Metrics (`evals/metrics/`)

- **Text (`cer.py`, `wer.py`):** Exact Match, Normalized Text Match, CER, WER. Normalization applies Unicode NFKC, collapses whitespace, and lowercases letters while **preserving all mathematical operators and symbols**.
- **Mathematics (`math_accuracy.py`):** Operator accuracy, negative sign accuracy, superscript/subscript preservation, fraction/root preservation, bracket accuracy, symbol-level error reporting, and safe AST-based expression matching. Unsupported LaTeX/symbolic forms are reported explicitly as `unevaluated`.
- **MCQ (`mcq_accuracy.py`):** Question text accuracy, option-label accuracy, option-text accuracy, option mapping accuracy, and missing/unexpected option detection.
- **Structural (`structural_accuracy.py`):** Schema validity, question-type accuracy, subject accuracy, completeness score, `is_incomplete_but_valid` distinction, and uncertainty reporting correctness.
- **Operational (`operational_metrics.py`):** Provider-reported `input_tokens`, `output_tokens`, `total_tokens`, `model`, `latency_ms`, `retry_count`, and success rate. Missing token counts stay `null`/unavailable.
- **Streaming (`streaming_metrics.py`):** SSE event schema validity, deterministic sequence order, duplicate/missing event detection, terminal event count, TTFE, total duration, and REST vs SSE parity.

## CLI Usage

```powershell
# Evaluate with precomputed predictions (zero API calls)
python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --predictions preds.jsonl

# Filter by category/split and limit sample count
python -m app.evaluation.runner --dataset evals/datasets/v1/mcq.jsonl --split test --limit 10

# Compare against a baseline report (reports regressions by metric and category)
python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --predictions preds.jsonl --baseline evals/reports/generated/baseline.json --tolerance 0.02

# Explicit live Gemini evaluation (opt-in only; requires GEMINI_API_KEY)
python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --live
```

## Regression & Reporting Rules

- Generated reports are written to `evals/reports/generated/` (gitignored) with timestamped filenames so historical reports are never overwritten.
- `compare_reports(...)` compares **both aggregate metrics and per-category metrics** across model IDs, prompt versions, and pipeline versions.
- `auto_approved` is always `False` — aggregate scores never automatically approve a model or prompt change.
- No LLM judge is called for deterministic OCR or extraction metrics.
