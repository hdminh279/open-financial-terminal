"""Uploaded document parsing, chunking, progressive indexing, and lifecycle services."""

from importlib import import_module
from typing import Any

from backend.services.documents.contracts import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_PAGES,
    DocumentParseError,
    DocumentQuotaExceededError,
    DocumentTooLargeError,
    PageContent,
    PageLimitExceededError,
    ParsedDocument,
    ParsedSection,
    TocEntry,
    UnsupportedDocumentError,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DocumentParserStrategy": ("backend.services.documents.base", "DocumentParserStrategy"),
    "DEFAULT_CHUNK_MAX_TOKENS": ("backend.services.documents.chunker", "DEFAULT_CHUNK_MAX_TOKENS"),
    "DEFAULT_CHUNK_OVERLAP_TOKENS": ("backend.services.documents.chunker", "DEFAULT_CHUNK_OVERLAP_TOKENS"),
    "DocumentChunk": ("backend.services.documents.chunker", "DocumentChunk"),
    "chunk_parsed_document": ("backend.services.documents.chunker", "chunk_parsed_document"),
    "DocxParserStrategy": ("backend.services.documents.docx_parser", "DocxParserStrategy"),
    "DocumentParserFactory": ("backend.services.documents.factory", "DocumentParserFactory"),
    "USER_UPLOADED_COLLECTION": ("backend.services.documents.indexer", "USER_UPLOADED_COLLECTION"),
    "UserDocumentIndexer": ("backend.services.documents.indexer", "UserDocumentIndexer"),
    "DocumentIngestionService": ("backend.services.documents.lifecycle", "DocumentIngestionService"),
    "OCREngine": ("backend.services.documents.ocr", "OCREngine"),
    "RapidOCREngine": ("backend.services.documents.ocr", "RapidOCREngine"),
    "PyMuPDFParserStrategy": ("backend.services.documents.pdf_parser", "PyMuPDFParserStrategy"),
    "APP_STATE_BUCKET": ("backend.services.documents.store", "APP_STATE_BUCKET"),
    "DEFAULT_TTL_SECONDS": ("backend.services.documents.store", "DEFAULT_TTL_SECONDS"),
    "MAX_ACTIVE_DOCS_PER_USER": ("backend.services.documents.store", "MAX_ACTIVE_DOCS_PER_USER"),
    "DocumentManifest": ("backend.services.documents.store", "DocumentManifest"),
    "DocumentStatus": ("backend.services.documents.store", "DocumentStatus"),
    "DocumentStore": ("backend.services.documents.store", "DocumentStore"),
    "sanitize_filename": ("backend.services.documents.store", "sanitize_filename"),
    "validate_doc_id": ("backend.services.documents.store", "validate_doc_id"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name), attr_name)
    globals()[name] = value
    return value


__all__ = [
    "APP_STATE_BUCKET",
    "DEFAULT_CHUNK_MAX_TOKENS",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_PAGES",
    "DEFAULT_TTL_SECONDS",
    "MAX_ACTIVE_DOCS_PER_USER",
    "USER_UPLOADED_COLLECTION",
    "DocumentChunk",
    "DocumentIngestionService",
    "DocumentManifest",
    "DocumentParseError",
    "DocumentParserFactory",
    "DocumentParserStrategy",
    "DocumentQuotaExceededError",
    "DocumentStatus",
    "DocumentStore",
    "DocumentTooLargeError",
    "DocxParserStrategy",
    "OCREngine",
    "PageContent",
    "PageLimitExceededError",
    "ParsedDocument",
    "ParsedSection",
    "PyMuPDFParserStrategy",
    "RapidOCREngine",
    "TocEntry",
    "UnsupportedDocumentError",
    "UserDocumentIndexer",
    "chunk_parsed_document",
    "sanitize_filename",
    "validate_doc_id",
]
