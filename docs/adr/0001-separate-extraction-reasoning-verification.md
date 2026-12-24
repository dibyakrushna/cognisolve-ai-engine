# ADR 0001: Separate Extraction, Reasoning, and Verification Stages

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

Multimodal screenshot question solving combines OCR/visual parsing, logical/mathematical reasoning, and answer verification. Merging these into a single prompt hides OCR errors, prevents deterministic math verification, and couples the entire pipeline to one vendor.

## Decision

Split the pipeline into independent modules:
- `app/extraction` — Google Gemini multimodal extraction with explicit uncertainty reporting.
- `app/reasoning` — OpenAI structured reasoning and explanation.
- `app/verification` — Deterministic SymPy and rule-based verification where technically possible.

Each stage communicates via provider-agnostic Pydantic v2 contracts.

## Consequences

- Easier to swap models/providers and evaluate each stage independently.
- OCR uncertainties can be surfaced and routed to `REVIEW` before solving.
- Slightly more orchestration overhead, mitigated by clean async interfaces.
