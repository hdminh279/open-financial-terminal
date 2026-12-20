"""Data contracts, guardrail constants, and exceptions for uploaded document parsing."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Guardrail & Parsing Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50 MB
DEFAULT_MAX_PAGES = 200
DEFAULT_FALLBACK_GROUP_PAGES = 10

SCANNED_PAGE_MAX_CHARS = 50
OCR_RENDER_DPI = 150
OCR_MAX_IMAGE_DIM = 2400

DOCX_MIN_OCR_IMAGE_DIM = 100
DOCX_MAX_OCR_IMAGES = 50
DOCX_MAX_ZIP_ENTRIES = 2000
DOCX_MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MB
DOCX_MAX_IMAGE_PIXELS = 25_000_000  # 25 MP cap against image decompression bombs

PDF_MAGIC_BYTES = b"%PDF-"
ZIP_MAGIC_PREFIXES = (b"PK\x03\x04", b"PK\x05\x06")
DOCX_REQUIRED_ENTRY = "word/document.xml"


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------


class DocumentParseError(Exception):
    """Base exception for document validation and parsing failures."""


class UnsupportedDocumentError(DocumentParseError):
    """Raised when uploaded bytes do not match a supported PDF or DOCX format."""


class DocumentTooLargeError(DocumentParseError):
    """Raised when uploaded bytes exceed allowed size or archive limits."""


class PageLimitExceededError(DocumentParseError):
    """Raised when a document exceeds the configured maximum page count."""


class DocumentQuotaExceededError(DocumentParseError):
    """Raised when a user already owns the maximum allowed number of active documents."""


# ---------------------------------------------------------------------------
# Immutable Output Data Contracts (Option B: Page-Preserving Sections)
# ---------------------------------------------------------------------------


class PageContent(BaseModel):
    """Markdown content extracted from a single page (or logical DOCX block)."""

    model_config = ConfigDict(frozen=True)

    page_number: int | None = Field(
        default=None,
        description="1-based page number for PDF documents; None for reflowable DOCX documents.",
    )
    markdown: str = Field(description="Cleaned Markdown text extracted from this page.")
    ocr_applied: bool = Field(
        default=False,
        description="True when offline OCR was executed on this page or its embedded images.",
    )


class TocEntry(BaseModel):
    """Single table-of-contents entry linked to a ParsedSection via section_id."""

    model_config = ConfigDict(frozen=True)

    section_id: str = Field(description="Stable identifier matching a ParsedSection.section_id.")
    title: str = Field(description="Human-readable heading or fallback range title.")
    level: int = Field(ge=1, description="1-based hierarchical heading depth.")
    start_page: int | None = Field(default=None, description="1-based starting page number if available.")
    end_page: int | None = Field(default=None, description="1-based ending page number if available.")


class ParsedSection(BaseModel):
    """Logical document section containing page-preserving Markdown blocks."""

    model_config = ConfigDict(frozen=True)

    section_id: str = Field(description="Unique section identifier within the parsed document.")
    title: str = Field(description="Section heading title.")
    level: int = Field(ge=1, description="1-based hierarchical heading depth.")
    start_page: int | None = Field(default=None, description="1-based starting page number if available.")
    end_page: int | None = Field(default=None, description="1-based ending page number if available.")
    pages: list[PageContent] = Field(
        default_factory=list,
        description="Ordered page blocks preserving exact page boundaries for citation and chunking.",
    )

    @property
    def content(self) -> str:
        """Return full section Markdown concatenated across all contained pages."""
        return "\n\n".join(page.markdown for page in self.pages if page.markdown.strip())


class ParsedDocument(BaseModel):
    """Uniform structured output returned by all DocumentParserStrategy implementations."""

    model_config = ConfigDict(frozen=True)

    filename: str = Field(description="Original uploaded filename.")
    file_type: Literal["pdf", "docx"] = Field(description="Detected authoritative document format.")
    sha256: str = Field(description="Hex-encoded SHA-256 checksum of raw document bytes.")
    page_count: int | None = Field(default=None, description="Total page count for PDF; None for DOCX.")
    used_toc_fallback: bool = Field(
        default=False,
        description="True when native bookmarks/headings were absent and fallback segmentation was used.",
    )
    ocr_pages: list[int] = Field(
        default_factory=list,
        description="1-based page numbers where OCR was executed (PDF only).",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal extraction or per-page OCR warnings captured during parsing.",
    )
    toc: list[TocEntry] = Field(default_factory=list, description="Structured document table of contents.")
    sections: list[ParsedSection] = Field(
        default_factory=list,
        description="Ordered document sections with page-level Markdown content.",
    )
