"""Unit tests for image signature validation, bounds checking, and preprocessing."""

from io import BytesIO

from PIL import Image
import pytest

from app.core.exceptions import ImageValidationError
from app.extraction.image_processor import (
    ImageProcessingConfig,
    detect_signature_format,
    validate_and_preprocess_image,
)


def _make_image_bytes(fmt: str, size: tuple[int, int] = (200, 100), color: str = "white") -> bytes:
    buf = BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt,expected_mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp")])
def test_supported_image_formats_pass(fmt: str, expected_mime: str) -> None:
    raw = _make_image_bytes(fmt)
    assert detect_signature_format(raw) == fmt
    processed = validate_and_preprocess_image(raw)
    assert processed.metadata.mime_type == expected_mime
    assert processed.metadata.original_width == 200
    assert processed.metadata.original_height == 100
    assert processed.metadata.was_resized is False


def test_empty_file_rejected() -> None:
    with pytest.raises(ImageValidationError) as exc:
        validate_and_preprocess_image(b"")
    assert exc.value.status_code == 400
    assert exc.value.error_code == "EMPTY_IMAGE"


def test_unsupported_file_signature_rejected() -> None:
    with pytest.raises(ImageValidationError) as exc:
        validate_and_preprocess_image(b"not-an-image-at-all")
    assert exc.value.status_code == 415
    assert exc.value.error_code == "UNSUPPORTED_IMAGE_FORMAT"


def test_oversized_upload_rejected() -> None:
    raw = _make_image_bytes("PNG", (128, 128))
    cfg = ImageProcessingConfig(max_upload_bytes=len(raw) - 1)
    with pytest.raises(ImageValidationError) as exc:
        validate_and_preprocess_image(raw, cfg)
    assert exc.value.status_code == 413
    assert exc.value.error_code == "IMAGE_TOO_LARGE"


def test_dimensions_too_small_rejected() -> None:
    raw = _make_image_bytes("PNG", (16, 16))
    with pytest.raises(ImageValidationError) as exc:
        validate_and_preprocess_image(raw)
    assert exc.value.error_code == "IMAGE_DIMENSIONS_TOO_SMALL"


def test_dimensions_too_large_rejected() -> None:
    raw = _make_image_bytes("PNG", (300, 100))
    cfg = ImageProcessingConfig(max_width=250, max_height=250)
    with pytest.raises(ImageValidationError) as exc:
        validate_and_preprocess_image(raw, cfg)
    assert exc.value.error_code == "IMAGE_DIMENSIONS_TOO_LARGE"


def test_oversized_image_is_resized_preserving_aspect_ratio() -> None:
    raw = _make_image_bytes("PNG", (1600, 800))
    cfg = ImageProcessingConfig(resize_max_dimension=800, enable_auto_resize=True)
    processed = validate_and_preprocess_image(raw, cfg)
    assert processed.metadata.was_resized is True
    assert processed.metadata.original_width == 1600
    assert processed.metadata.original_height == 800
    assert processed.metadata.processed_width == 800
    assert processed.metadata.processed_height == 400


def test_corrupt_image_with_valid_signature_rejected() -> None:
    fake_png = b"\x89PNG\r\n\x1a\n" + b"corrupted-body"
    with pytest.raises(ImageValidationError) as exc:
        validate_and_preprocess_image(fake_png)
    assert exc.value.error_code == "CORRUPT_IMAGE"


def test_webp_resize_preserves_aspect_ratio_and_does_not_mutate_global_max_pixels() -> None:
    before = Image.MAX_IMAGE_PIXELS
    raw = _make_image_bytes("WEBP", (1200, 600))
    cfg = ImageProcessingConfig(resize_max_dimension=600, enable_auto_resize=True)
    processed = validate_and_preprocess_image(raw, cfg)
    assert processed.metadata.original_format == "webp"
    assert processed.metadata.was_resized is True
    assert processed.metadata.processed_width == 600
    assert processed.metadata.processed_height == 300
    assert Image.MAX_IMAGE_PIXELS == before


def test_jpeg_resize_converts_rgba_to_rgb_safely() -> None:
    buf = BytesIO()
    Image.new("RGBA", (1000, 500), color=(255, 0, 0, 128)).convert("RGB").save(buf, format="JPEG")
    raw = buf.getvalue()
    cfg = ImageProcessingConfig(resize_max_dimension=500, enable_auto_resize=True)
    processed = validate_and_preprocess_image(raw, cfg)
    assert processed.metadata.was_resized is True
    assert processed.metadata.processed_width == 500
    assert processed.metadata.processed_height == 250


def test_save_image_high_quality_converts_rgba_for_jpeg() -> None:
    from app.extraction.image_processor import _save_image_high_quality

    rgba = Image.new("RGBA", (64, 64), color=(10, 20, 30, 128))
    jpeg_bytes = _save_image_high_quality(rgba, "JPEG")
    assert jpeg_bytes.startswith(b"\xff\xd8\xff")


def test_jpeg_exif_orientation_is_transposed() -> None:
    img = Image.new("RGB", (200, 100), color="white")
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW (200x100 -> 100x200)
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    processed = validate_and_preprocess_image(buf.getvalue())
    assert processed.metadata.original_width == 100
    assert processed.metadata.original_height == 200
