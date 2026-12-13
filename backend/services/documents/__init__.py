"""Uploaded document parsing, chunking, progressive indexing, and lifecycle services."""

from backend.services.documents.base import DocumentParserStrategy
from backend.services.documents.chunker import (
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    DocumentChunk,
    chunk_parsed_document,
)
from backend.services.documents.contracts import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_PAGES,
    DocumentParseError,
    DocumentTooLargeError,
    PageContent,
    PageLimitExceededError,
    ParsedDocument,
    ParsedSection,
    TocEntry,
    UnsupportedDocumentError,
)
from backend.services.documents.docx_parser import DocxParserStrategy
from backend.services.documents.factory import DocumentParserFactory
from backend.services.documents.indexer import USER_UPLOADED_COLLECTION, UserDocumentIndexer
from backend.services.documents.lifecycle import DocumentIngestionService, DocumentQuotaExceededError
from backend.services.documents.ocr import OCREngine, RapidOCREngine
from backend.services.documents.pdf_parser import PyMuPDFParserStrategy
from backend.services.documents.store import (
    APP_STATE_BUCKET,
    DEFAULT_TTL_SECONDS,
    MAX_ACTIVE_DOCS_PER_USER,
    DocumentManifest,
    DocumentStatus,
    DocumentStore,
    sanitize_filename,
    validate_doc_id,
)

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
