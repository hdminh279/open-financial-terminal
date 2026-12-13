"""DOCX parser strategy with Zip-bomb guardrails, Markdown tables, and selective image OCR."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import zipfile
from pathlib import Path

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.services.documents.base import DocumentParserStrategy
from backend.services.documents.contracts import (
    DEFAULT_MAX_PAGES,
    DOCX_MAX_OCR_IMAGES,
    DOCX_MAX_UNCOMPRESSED_BYTES,
    DOCX_MAX_ZIP_ENTRIES,
    DOCX_MIN_OCR_IMAGE_DIM,
    DOCX_REQUIRED_ENTRY,
    DocumentParseError,
    DocumentTooLargeError,
    PageContent,
    ParsedDocument,
    ParsedSection,
    TocEntry,
    UnsupportedDocumentError,
)
from backend.services.documents.ocr import OCREngine, prepare_image_for_ocr, sanitize_text

logger = logging.getLogger(__name__)

_HEADING_STYLE_RE = re.compile(r"^heading\s+(\d+)$", re.IGNORECASE)
_BLIP_TAG_SUFFIX = "}blip"
_EMBED_ATTR_SUFFIX = "}embed"


class DocxParserStrategy(DocumentParserStrategy):
    """Parses OOXML DOCX files by headings, tables, paragraphs, and embedded-image OCR."""

    def __init__(self, ocr_engine: OCREngine | None = None) -> None:
        self._ocr_engine = ocr_engine

    def parse(
        self,
        data: bytes,
        filename: str,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,  # noqa: ARG002 - DOCX has no fixed pagination
        enable_ocr: bool = True,
    ) -> ParsedDocument:
        """Parse DOCX bytes in document order into TOC entries and Markdown sections."""
        if not data:
            raise DocumentParseError("DOCX document content is empty.")

        _validate_docx_archive(data, filename)
        sha256 = hashlib.sha256(data).hexdigest()

        try:
            doc = docx.Document(io.BytesIO(data))
        except Exception as exc:
            raise DocumentParseError(f"Failed to open DOCX '{filename}': file may be corrupted.") from exc

        warnings: list[str] = []
        raw_sections: list[tuple[str, int, list[str], bool]] = []
        current_title: str | None = None
        current_level = 1
        current_blocks: list[str] = []
        current_ocr_applied = False
        has_native_headings = False
        ocr_images_processed = 0

        def flush_current() -> None:
            nonlocal current_blocks, current_ocr_applied
            if current_title is None and not current_blocks:
                return
            raw_sections.append((current_title or "Document Body", current_level, current_blocks, current_ocr_applied))
            current_blocks = []
            current_ocr_applied = False

        for block in _iter_docx_blocks(doc):
            if isinstance(block, Paragraph):
                heading_level = _extract_docx_heading_level(block)
                para_text = sanitize_text(block.text)

                if heading_level is not None and para_text:
                    has_native_headings = True
                    flush_current()
                    current_title = para_text
                    current_level = heading_level
                elif para_text:
                    current_blocks.append(para_text)

                if enable_ocr and self._ocr_engine is not None:
                    image_texts, ocr_images_processed = self._extract_paragraph_image_ocr(
                        block,
                        doc,
                        ocr_images_processed,
                        warnings,
                    )
                    if image_texts:
                        current_blocks.extend(image_texts)
                        current_ocr_applied = True
            elif isinstance(block, Table):
                table_md = _table_to_markdown(block)
                if table_md:
                    current_blocks.append(table_md)

        flush_current()
        if not raw_sections:
            raw_sections.append(("Document Body", 1, [], False))

        toc_entries: list[TocEntry] = []
        sections: list[ParsedSection] = []
        for idx, (title, level, blocks, ocr_flag) in enumerate(raw_sections):
            section_id = f"sec_{idx + 1:03d}"
            markdown = "\n\n".join(b for b in blocks if b.strip())
            pages = [PageContent(page_number=None, markdown=markdown, ocr_applied=ocr_flag)] if markdown else []
            sections.append(
                ParsedSection(
                    section_id=section_id,
                    title=title,
                    level=level,
                    start_page=None,
                    end_page=None,
                    pages=pages,
                )
            )
            toc_entries.append(
                TocEntry(
                    section_id=section_id,
                    title=title,
                    level=level,
                    start_page=None,
                    end_page=None,
                )
            )

        return ParsedDocument(
            filename=filename,
            file_type="docx",
            sha256=sha256,
            page_count=None,
            used_toc_fallback=not has_native_headings,
            ocr_pages=[],
            warnings=warnings,
            toc=toc_entries,
            sections=sections,
        )

    def _extract_paragraph_image_ocr(
        self,
        paragraph: Paragraph,
        doc: DocxDocument,
        processed_count: int,
        warnings: list[str],
    ) -> tuple[list[str], int]:
        """Run selective OCR on embedded images inside a DOCX paragraph with pixel and count caps."""
        if self._ocr_engine is None:
            return [], processed_count

        extracted_blocks: list[str] = []
        for elem in paragraph._element.iter():
            if not elem.tag.endswith(_BLIP_TAG_SUFFIX):
                continue
            rel_id = next((val for attr, val in elem.attrib.items() if attr.endswith(_EMBED_ATTR_SUFFIX)), None)
            if not rel_id or rel_id not in doc.part.related_parts:
                continue

            if processed_count >= DOCX_MAX_OCR_IMAGES:
                warning_msg = f"Reached embedded image OCR cap ({DOCX_MAX_OCR_IMAGES}); skipped remaining images."
                if warning_msg not in warnings:
                    warnings.append(warning_msg)
                break

            processed_count += 1
            try:
                raw_blob = doc.part.related_parts[rel_id].blob
                png_bytes = prepare_image_for_ocr(raw_blob, min_dim=DOCX_MIN_OCR_IMAGE_DIM)
                if png_bytes is None:
                    continue
                ocr_text = sanitize_text(self._ocr_engine.extract_text(png_bytes))
                if ocr_text:
                    extracted_blocks.append(f"[Image OCR]\n{ocr_text}")
            except Exception as exc:
                logger.warning("Embedded DOCX image OCR failed (rel=%s): %s", rel_id, exc)
                warnings.append(f"Embedded image OCR failed for relation '{rel_id}'; skipped image.")

        return extracted_blocks, processed_count


def _validate_docx_archive(data: bytes, filename: str) -> None:
    """Validate DOCX ZIP archive integrity and block Zip bombs or path traversal entries."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > DOCX_MAX_ZIP_ENTRIES:
                raise DocumentTooLargeError(
                    f"DOCX '{filename}' contains {len(infos)} archive entries, exceeding limit {DOCX_MAX_ZIP_ENTRIES}."
                )

            total_uncompressed = 0
            has_document_xml = False
            for info in infos:
                normalized_parts = Path(info.filename).parts
                if info.filename.startswith("/") or ".." in normalized_parts:
                    raise DocumentParseError(f"DOCX '{filename}' contains unsafe archive path '{info.filename}'.")
                if info.filename == DOCX_REQUIRED_ENTRY:
                    has_document_xml = True
                total_uncompressed += max(0, info.file_size)
                if total_uncompressed > DOCX_MAX_UNCOMPRESSED_BYTES:
                    raise DocumentTooLargeError(
                        f"DOCX '{filename}' uncompressed size exceeds safe limit of "
                        f"{DOCX_MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MB."
                    )

            if not has_document_xml:
                raise UnsupportedDocumentError(f"Archive '{filename}' is not a valid DOCX document.")
    except DocumentParseError:
        raise
    except zipfile.BadZipFile as exc:
        raise DocumentParseError(f"DOCX '{filename}' is not a valid ZIP archive.") from exc


def _iter_docx_blocks(doc: DocxDocument) -> list[Paragraph | Table]:
    """Return top-level Paragraph and Table objects in exact document appearance order."""
    blocks: list[Paragraph | Table] = []
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            blocks.append(Paragraph(child, doc))
        elif isinstance(child, CT_Tbl):
            blocks.append(Table(child, doc))
    return blocks


def _extract_docx_heading_level(paragraph: Paragraph) -> int | None:
    """Return 1-based heading level if paragraph uses a Word Heading/Title style."""
    style_name = (paragraph.style.name or "").strip() if paragraph.style else ""
    if not style_name:
        return None
    if style_name.lower() == "title":
        return 1
    match = _HEADING_STYLE_RE.match(style_name)
    return max(1, int(match.group(1))) if match else None


def _table_to_markdown(table: Table) -> str:
    """Convert a python-docx Table to clean GitHub-Flavored Markdown."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [sanitize_text(cell.text).replace("\n", " ").replace("|", "\\|") for cell in row.cells]
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, separator, *body])
