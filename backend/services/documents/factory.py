"""Factory for validating uploaded documents and selecting the matching parser strategy."""

from __future__ import annotations

import io
import zipfile
from typing import Literal

from backend.services.documents.base import DocumentParserStrategy
from backend.services.documents.contracts import (
    DEFAULT_MAX_BYTES,
    DOCX_REQUIRED_ENTRY,
    PDF_MAGIC_BYTES,
    ZIP_MAGIC_PREFIXES,
    DocumentParseError,
    DocumentTooLargeError,
    UnsupportedDocumentError,
)
from backend.services.documents.docx_parser import DocxParserStrategy
from backend.services.documents.ocr import OCREngine, get_default_ocr_engine
from backend.services.documents.pdf_parser import PyMuPDFParserStrategy


class DocumentParserFactory:
    """Factory that validates document size, detects format via magic bytes, and returns a Strategy."""

    @staticmethod
    def detect_file_type(data: bytes, filename: str = "") -> Literal["pdf", "docx"]:
        """Identify authoritative document type using magic bytes (never trusting file extensions)."""
        if data.startswith(PDF_MAGIC_BYTES):
            return "pdf"

        if data.startswith(ZIP_MAGIC_PREFIXES):
            try:
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    if DOCX_REQUIRED_ENTRY in archive.namelist():
                        return "docx"
            except zipfile.BadZipFile as exc:
                raise UnsupportedDocumentError(
                    f"File '{filename}' has ZIP header bytes but is not a valid DOCX archive."
                ) from exc

        raise UnsupportedDocumentError(
            f"Unsupported document format for '{filename}'. Only valid PDF and DOCX files are accepted."
        )

    @classmethod
    def create(
        cls,
        data: bytes,
        filename: str,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        ocr_engine: OCREngine | None = None,
    ) -> DocumentParserStrategy:
        """Validate byte-size bounds, detect file type, and instantiate the matching Strategy."""
        if not data:
            raise DocumentParseError(f"Uploaded document '{filename}' is empty.")
        if len(data) > max_bytes:
            raise DocumentTooLargeError(
                f"Document '{filename}' size ({len(data)} bytes) exceeds limit of {max_bytes} bytes."
            )

        file_type = cls.detect_file_type(data, filename)
        engine = ocr_engine if ocr_engine is not None else get_default_ocr_engine()

        if file_type == "pdf":
            return PyMuPDFParserStrategy(ocr_engine=engine)
        if file_type == "docx":
            return DocxParserStrategy(ocr_engine=engine)

        raise UnsupportedDocumentError(f"No parser strategy registered for file type '{file_type}'.")
