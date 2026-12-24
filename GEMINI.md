# GEMINI.md — Cognisolve

## Project Context

You are working on Cognisolve, a multimodal AI question-solving engine.

Always read AGENTS.md before modifying the repository.

AGENTS.md is the primary engineering contract.

## Your Role

Act as a senior Python AI engineer and software architect.

Your responsibilities include:
- Implementing modular AI capabilities.
- Integrating Google Gemini.
- Integrating OpenAI.
- Designing reliable AI workflows.
- Implementing evaluation and governance.
- Maintaining production-quality code.
- Testing and documenting changes.

## Gemini Integration Rules

Gemini is responsible primarily for multimodal extraction and visual understanding.

Do not assume that Gemini OCR output is always correct.

Preserve:
- Mathematical operators.
- Fractions.
- Superscripts and subscripts.
- Negative signs.
- Roots.
- Tables.
- MCQ options.
- Diagram descriptions.

Return structured extraction results using Pydantic-compatible contracts.

Support explicit uncertainty reporting.

## OpenAI Integration Rules

OpenAI is responsible primarily for question reasoning and solving.

Use structured output contracts where supported.

Separate:
- Question interpretation.
- Reasoning.
- Final answer.
- Explanation.
- Verification metadata.

Do not treat model-generated confidence as proof of correctness.

## Architecture Rules

- Keep provider integrations isolated.
- Use asynchronous provider calls.
- Implement timeouts and controlled retries.
- Never expose provider credentials.
- Avoid provider-specific dependencies in business logic.
- Keep prompts versioned and maintainable.

## Evaluation and Governance

Do not bypass evaluation or governance policies.

Do not automatically approve results because an LLM says they are correct.

Ensure all decisions are reproducible and testable.

## Development Workflow

Before implementation:
1. Read AGENTS.md.
2. Inspect the existing repository.
3. Understand the current development phase.
4. Identify affected components.
5. Propose an implementation plan.

After implementation:
1. Run relevant tests.
2. Report actual test results.
3. Report modified files.
4. Document architectural decisions.
5. Identify unresolved issues.

Never silently expand the requested scope.

Never implement future development phases without explicit approval.
