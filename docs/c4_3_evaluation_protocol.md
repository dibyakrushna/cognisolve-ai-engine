# Cognisolve Stage C4.3 — Comparative Evaluation & Holdout Protocol

## 1. Purpose

Defines the controlled paired evaluation protocol comparing:
- **Baseline:** `REASONING_PROMPT_VERSION = "1.0.0"` (production default)
- **Candidate:** `REASONING_PROMPT_VERSION_V3 = "3.0.0"` (opt-in rich-context reasoning)

> **Important:** Automated offline runs verify infrastructure, serialization, context resolution, multipart integrity, uncertainty propagation, and governance invariants only. They do **not** measure live model answer quality.

## 2. Human-Review Explanation Rubric (Blinded)

Reviewers evaluate anonymized outputs (prompt-version labels hidden where practical) against the original case and reference rubric. Score each dimension **0 (fail), 1 (partial), or 2 (strong)** and record reviewer disagreements separately from factual correctness:

1. **Correctness:** Final answer / subanswers match ground truth without fabricated steps.
2. **Relevance:** Directly answers the requested question and solving instruction.
3. **Logical Coherence:** Steps follow validly with no contradictions or unstated leaps.
4. **Completeness:** Addresses all required subparts, units, and constraints.
5. **Clarity:** Clear, well-structured wording appropriate for the explanation level.
6. **Faithfulness to Source Evidence:** Grounded in supplied shared contexts, tables, diagrams, code, or chemical notation; never invents missing values.
7. **Uncertainty Disclosure:** Explicitly flags ambiguous, cropped, missing, or unresolved prerequisites.

Do **not** invent or backfill human review scores in automated reports.

## 3. Holdout Protection Protocol

1. **Develop on `dev.jsonl`:** Iterate on runner/metrics/prompt hypotheses using `dev` only.
2. **Freeze:** Lock runner code, metrics, prompt versions, model parameters, and acceptance criteria.
3. **Validate on `validation.jsonl`:** Run paired comparison and inspect per-domain/category deltas.
4. **Single Holdout Run:** Run `holdout.jsonl` **once** after protocol freeze using explicit `--allow-holdout`. Record timestamp, Git commit hash, model ID, and prompt versions.
5. **No Tuning on Holdout:** Never adjust prompts, thresholds, or scoring rules in response to holdout outcomes.

## 4. Opt-In Live Evaluation Safeguards

- Live calls are **disabled by default** and require explicit `--live` plus explicit user authorization.
- Required environment configuration: `OPENAI_API_KEY`, `OPENAI_MODEL` (optional: `MODEL_PRICING_JSON`).
- Never log API keys, credentials, or complete sensitive request payloads.
- Always distinguish `offline_mock_or_fixture` from `live_openai` in saved reports.
- Keep `REASONING_PROMPT_VERSION = "1.0.0"` as production default until live paired evaluation demonstrates clear gains with **0% false `VERIFIED`**.
