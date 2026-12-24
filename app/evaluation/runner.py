"""CLI evaluation runner for Cognisolve extraction datasets.

Usage:
    python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl
    python -m app.evaluation.runner --dataset evals/datasets/v1/mcq.jsonl --predictions preds.jsonl
    python -m app.evaluation.runner --dataset evals/datasets/v1/mathematics.jsonl --live
"""

import argparse
import asyncio
from pathlib import Path
import sys

from app.core.config import Settings
from app.extraction.image_processor import ImageProcessingConfig
from app.extraction.schemas import ExtractionResponse
from app.extraction.service import ExtractionService
from app.providers.gemini import GoogleGenAIGeminiProvider
from evals.runners.benchmark_runner import compare_reports, load_report
from evals.runners.dataset_runner import (
    build_evaluation_report,
    load_jsonl_dataset,
    load_predictions_jsonl,
    save_report,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.evaluation.runner",
        description="Deterministic evaluation runner for Cognisolve Gemini extraction.",
    )
    parser.add_argument("--dataset", required=True, help="Path to JSONL evaluation dataset.")
    parser.add_argument("--category", default=None, help="Optional category filter.")
    parser.add_argument("--split", default=None, help="Optional split filter (train/dev/test).")
    parser.add_argument("--limit", type=int, default=None, help="Maximum samples to evaluate.")
    parser.add_argument("--eval-id", default=None, help="Optional explicit evaluation ID.")
    parser.add_argument(
        "--predictions",
        default=None,
        help="Path to precomputed ExtractionResponse JSONL (avoids live API calls).",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Optional baseline EvaluationReport JSON path for regression comparison.",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Regression comparison tolerance threshold (default: 0.02).",
    )
    parser.add_argument(
        "--output-dir",
        default="evals/reports/generated",
        help="Directory for timestamped JSON evaluation reports.",
    )
    parser.add_argument(
        "--verify-checksums",
        action="store_true",
        help="Verify SHA-256 checksums for referenced image files.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 1 when baseline comparison detects regressions.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicit opt-in to execute live Gemini API calls (requires GEMINI_API_KEY).",
    )
    return parser


async def _run_live_extraction(
    records,
    settings: Settings,
) -> tuple[dict[str, ExtractionResponse], dict[str, str]]:
    if not settings.has_gemini_key:
        raise RuntimeError("GEMINI_API_KEY is required when --live is enabled.")
    assert settings.gemini_api_key is not None
    provider = GoogleGenAIGeminiProvider(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
        retry_base_delay_seconds=settings.gemini_retry_base_delay_seconds,
        temperature=settings.gemini_temperature,
    )
    service = ExtractionService(
        provider=provider,
        model_name=settings.gemini_model,
        image_config=ImageProcessingConfig(
            max_upload_bytes=settings.extraction_max_upload_bytes,
            max_width=settings.extraction_max_image_width,
            max_height=settings.extraction_max_image_height,
            min_dimension=settings.extraction_min_image_dimension,
            resize_max_dimension=settings.extraction_resize_max_dimension,
            enable_auto_resize=settings.extraction_enable_auto_resize,
        ),
        prompt_version=settings.extraction_prompt_version,
        enable_conditional_reextraction=settings.extraction_enable_conditional_reextraction,
    )
    predictions: dict[str, ExtractionResponse] = {}
    errors: dict[str, str] = {}
    try:
        for record in records:
            img_path = Path(record.image_path)
            if not img_path.exists():
                errors[record.test_id] = f"Image file not found: {img_path}"
                continue
            try:
                resp = await service.extract(
                    image_bytes=img_path.read_bytes(),
                    request_id=record.test_id,
                )
                predictions[record.test_id] = resp
            except Exception as exc:
                errors[record.test_id] = f"{type(exc).__name__}: {exc}"
    finally:
        await provider.close()
    return predictions, errors


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = Settings()

    dataset_path = Path(args.dataset)
    records = load_jsonl_dataset(
        dataset_path,
        category=args.category,
        split=args.split,
        limit=args.limit,
        verify_checksums=args.verify_checksums,
    )

    predictions: dict[str, ExtractionResponse] = {}
    errors: dict[str, str] = {}

    if args.predictions:
        predictions = load_predictions_jsonl(Path(args.predictions))
    elif args.live:
        predictions, errors = asyncio.run(_run_live_extraction(records, settings))

    report = build_evaluation_report(
        records=records,
        predictions=predictions,
        dataset_path=str(dataset_path),
        evaluation_id=args.eval_id,
        model_id=settings.gemini_model if args.live else None,
        prompt_version=settings.extraction_prompt_version,
        errors=errors,
    )

    has_regressions = False
    if args.baseline:
        baseline_report = load_report(Path(args.baseline))
        comparison = compare_reports(baseline_report, report, tolerance=args.tolerance)
        report.regression_comparison = comparison.model_dump(mode="json")
        has_regressions = comparison.has_regressions

    saved_path = save_report(report, Path(args.output_dir))
    print(f"Evaluation complete: {report.evaluation_id}")
    print(f"Samples: {report.sample_count} (success={report.success_count}, failed={report.failure_count})")
    print(f"Report saved to: {saved_path}")
    if args.fail_on_regression and has_regressions:
        print("Regressions detected against baseline report.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
