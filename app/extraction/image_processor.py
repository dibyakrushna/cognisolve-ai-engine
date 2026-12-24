"""Safe image signature validation, decoding, dimension checks, and preprocessing."""

from dataclasses import dataclass
from io import BytesIO
import warnings

from fastapi import status
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.exceptions import ImageValidationError
from app.extraction.schemas import ImageMetadata

SUPPORTED_FORMATS: dict[str, tuple[str, str]] = {
    "PNG": ("png", "image/png"),
    "JPEG": ("jpeg", "image/jpeg"),
    "WEBP": ("webp", "image/webp"),
}


@dataclass(frozen=True, slots=True)
class ImageProcessingConfig:
    """Validation and preprocessing bounds for uploaded question screenshots."""

    max_upload_bytes: int = 10 * 1024 * 1024
    max_width: int = 4096
    max_height: int = 4096
    min_dimension: int = 32
    resize_max_dimension: int = 2048
    enable_auto_resize: bool = True


@dataclass(frozen=True, slots=True)
class ProcessedImage:
    """Validated and optionally resized image bytes paired with safe metadata."""

    data: bytes
    metadata: ImageMetadata


def detect_signature_format(data: bytes) -> str | None:
    """Detect supported image format strictly from leading magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _save_image_high_quality(image: Image.Image, fmt: str) -> bytes:
    buffer = BytesIO()
    if fmt == "PNG":
        image.save(buffer, format="PNG", optimize=True)
    elif fmt == "JPEG":
        rgb = image.convert("RGB") if image.mode not in ("RGB", "L") else image
        rgb.save(buffer, format="JPEG", quality=92, optimize=True)
    elif fmt == "WEBP":
        image.save(buffer, format="WEBP", quality=92, method=4)
    else:
        raise ImageValidationError(
            f"Unsupported image format '{fmt}'.",
            error_code="UNSUPPORTED_IMAGE_FORMAT",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )
    return buffer.getvalue()


def validate_and_preprocess_image(
    data: bytes,
    config: ImageProcessingConfig | None = None,
) -> ProcessedImage:
    """Validate signature, size, dimensions, decode safely, and resize oversized images."""
    cfg = config or ImageProcessingConfig()

    if not data:
        raise ImageValidationError(
            "Uploaded image file is empty.",
            error_code="EMPTY_IMAGE",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    original_size = len(data)
    if original_size > cfg.max_upload_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {cfg.max_upload_bytes} bytes.",
            error_code="IMAGE_TOO_LARGE",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        )

    sig_format = detect_signature_format(data)
    if sig_format is None or sig_format not in SUPPORTED_FORMATS:
        raise ImageValidationError(
            "Unsupported image format. Supported formats: PNG, JPEG, WebP.",
            error_code="UNSUPPORTED_IMAGE_FORMAT",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )

    max_pixels = cfg.max_width * cfg.max_height

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as img:
                decoded_format = (img.format or "").upper()
                if decoded_format != sig_format:
                    raise ImageValidationError(
                        "Image header signature does not match decoded image format.",
                        error_code="IMAGE_SIGNATURE_MISMATCH",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )

                raw_w, raw_h = img.size
                if raw_w < cfg.min_dimension or raw_h < cfg.min_dimension:
                    raise ImageValidationError(
                        f"Image dimensions ({raw_w}x{raw_h}) are below the minimum "
                        f"of {cfg.min_dimension}px.",
                        error_code="IMAGE_DIMENSIONS_TOO_SMALL",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )
                if raw_w > cfg.max_width or raw_h > cfg.max_height or (raw_w * raw_h) > max_pixels:
                    raise ImageValidationError(
                        f"Image dimensions ({raw_w}x{raw_h}) exceed maximum allowed "
                        f"{cfg.max_width}x{cfg.max_height}px.",
                        error_code="IMAGE_DIMENSIONS_TOO_LARGE",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )

                img.load()
                oriented = ImageOps.exif_transpose(img)
                if oriented is None:
                    oriented = img
                orig_w, orig_h = oriented.size

                if orig_w < cfg.min_dimension or orig_h < cfg.min_dimension:
                    raise ImageValidationError(
                        f"Image dimensions ({orig_w}x{orig_h}) are below the minimum "
                        f"of {cfg.min_dimension}px.",
                        error_code="IMAGE_DIMENSIONS_TOO_SMALL",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )

                if (
                    orig_w > cfg.max_width
                    or orig_h > cfg.max_height
                    or (orig_w * orig_h) > max_pixels
                ):
                    raise ImageValidationError(
                        f"Image dimensions ({orig_w}x{orig_h}) exceed maximum allowed "
                        f"{cfg.max_width}x{cfg.max_height}px.",
                        error_code="IMAGE_DIMENSIONS_TOO_LARGE",
                        status_code=status.HTTP_400_BAD_REQUEST,
                    )

                fmt_label, mime_type = SUPPORTED_FORMATS[sig_format]
                was_resized = False
                output_bytes = data
                proc_w, proc_h = orig_w, orig_h

                max_side = max(orig_w, orig_h)
                if cfg.enable_auto_resize and max_side > cfg.resize_max_dimension:
                    scale = cfg.resize_max_dimension / float(max_side)
                    proc_w = max(1, round(orig_w * scale))
                    proc_h = max(1, round(orig_h * scale))
                    resized = oriented.resize((proc_w, proc_h), Image.Resampling.LANCZOS)
                    output_bytes = _save_image_high_quality(resized, sig_format)
                    was_resized = True
                elif oriented is not img:
                    output_bytes = _save_image_high_quality(oriented, sig_format)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(
            "Unable to decode uploaded image safely.",
            error_code="CORRUPT_IMAGE",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc

    return ProcessedImage(
        data=output_bytes,
        metadata=ImageMetadata(
            original_format=fmt_label,
            mime_type=mime_type,
            original_width=orig_w,
            original_height=orig_h,
            processed_width=proc_w,
            processed_height=proc_h,
            original_bytes=original_size,
            processed_bytes=len(output_bytes),
            was_resized=was_resized,
        ),
    )
