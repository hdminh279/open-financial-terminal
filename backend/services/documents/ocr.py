"""Selective offline OCR engine and text/image sanitization helpers."""

from __future__ import annotations

import io
import logging
import re
import threading
from typing import Any, Protocol

from PIL import Image

from backend.services.documents.contracts import (
    DOCX_MAX_IMAGE_PIXELS,
    OCR_MAX_IMAGE_DIM,
    DocumentParseError,
)

logger = logging.getLogger(__name__)

_INVISIBLE_CHARS_RE = re.compile(r"[\x00\u200b\u200c\u200d\u2060\ufeff]")

_default_ocr_lock = threading.Lock()
_default_ocr_engine: RapidOCREngine | None = None


class OCREngine(Protocol):
    """Protocol for pluggable OCR engines (enables fast offline unit-test mocking)."""

    def extract_text(self, image_bytes: bytes) -> str:
        """Recognize text from encoded image bytes and return cleaned plain text."""
        ...


class RapidOCREngine:
    """Thread-safe lazy-loaded wrapper around RapidOCR ONNX CPU inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._engine: Any = None

    def _get_engine(self) -> Any:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    from rapidocr_onnxruntime import RapidOCR

                    logger.info("Lazy-loading RapidOCR ONNX runtime engine on CPU.")
                    self._engine = RapidOCR()
        return self._engine

    def extract_text(self, image_bytes: bytes) -> str:
        """Run RapidOCR on PNG/JPEG bytes and return newline-joined text."""
        engine = self._get_engine()
        result, _ = engine(image_bytes)
        if not result:
            return ""
        lines = [str(item[1]).strip() for item in result if item and len(item) >= 2 and str(item[1]).strip()]
        return sanitize_text("\n".join(lines))


def get_default_ocr_engine() -> RapidOCREngine:
    """Return a shared lazy-loaded RapidOCREngine singleton."""
    global _default_ocr_engine
    if _default_ocr_engine is None:
        with _default_ocr_lock:
            if _default_ocr_engine is None:
                _default_ocr_engine = RapidOCREngine()
    return _default_ocr_engine


def sanitize_text(text: str) -> str:
    """Strip invisible control/zero-width characters and trim outer whitespace."""
    if not text:
        return ""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    return cleaned.replace("\r\n", "\n").replace("\r", "\n").strip()


def prepare_image_for_ocr(
    image_bytes: bytes,
    *,
    min_dim: int = 1,
    max_dim: int = OCR_MAX_IMAGE_DIM,
) -> bytes | None:
    """Validate image pixel limits, filter tiny icons, and downscale oversized images to PNG bytes."""
    previous_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = DOCX_MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
            if width < min_dim or height < min_dim:
                return None
            if width * height > DOCX_MAX_IMAGE_PIXELS:
                raise DocumentParseError(f"Embedded image pixel count ({width}x{height}) exceeds safe limit.")
            if max(width, height) > max_dim:
                img.thumbnail((max_dim, max_dim))
            rgb = img.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue()
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max_pixels
