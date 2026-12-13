"""PDF parser strategy using PyMuPDF, pymupdf4llm, 2-tier TOC fallback, and selective OCR."""

from __future__ import annotations

import hashlib
import logging
import statistics

import pymupdf
import pymupdf4llm

from backend.services.documents.base import DocumentParserStrategy
from backend.services.documents.contracts import (
    DEFAULT_FALLBACK_GROUP_PAGES,
    DEFAULT_MAX_PAGES,
    OCR_MAX_IMAGE_DIM,
    OCR_RENDER_DPI,
    SCANNED_PAGE_MAX_CHARS,
    DocumentParseError,
    PageContent,
    PageLimitExceededError,
    ParsedDocument,
    ParsedSection,
    TocEntry,
)
from backend.services.documents.ocr import OCREngine, sanitize_text

logger = logging.getLogger(__name__)


class PyMuPDFParserStrategy(DocumentParserStrategy):
    """Parses PDF files with PyMuPDF4LLM, bookmark/font/page-group TOC, and selective OCR."""

    def __init__(
        self,
        ocr_engine: OCREngine | None = None,
        *,
        fallback_group_pages: int = DEFAULT_FALLBACK_GROUP_PAGES,
    ) -> None:
        self._ocr_engine = ocr_engine
        self._fallback_group_pages = max(1, fallback_group_pages)

    def parse(
        self,
        data: bytes,
        filename: str,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,
        enable_ocr: bool = True,
    ) -> ParsedDocument:
        """Parse PDF bytes into structured TOC entries and page-preserving Markdown sections."""
        if not data:
            raise DocumentParseError("PDF document content is empty.")

        sha256 = hashlib.sha256(data).hexdigest()
        try:
            doc = pymupdf.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise DocumentParseError(f"Failed to open PDF '{filename}': file may be corrupted.") from exc

        try:
            if doc.is_encrypted or doc.needs_pass:
                raise DocumentParseError(f"Password-protected PDF '{filename}' is not supported.")

            page_count = doc.page_count
            if page_count == 0:
                raise DocumentParseError(f"PDF '{filename}' contains no pages.")
            if page_count > max_pages:
                raise PageLimitExceededError(
                    f"PDF '{filename}' has {page_count} pages, exceeding the limit of {max_pages}."
                )

            page_map, ocr_pages, warnings = self._extract_pages(doc, enable_ocr=enable_ocr)
            raw_toc, used_fallback = self._extract_toc(doc, page_count)
            toc_entries, sections = self._assemble_sections(raw_toc, page_map, page_count)

            return ParsedDocument(
                filename=filename,
                file_type="pdf",
                sha256=sha256,
                page_count=page_count,
                used_toc_fallback=used_fallback,
                ocr_pages=ocr_pages,
                warnings=warnings,
                toc=toc_entries,
                sections=sections,
            )
        finally:
            doc.close()

    def _extract_pages(
        self,
        doc: pymupdf.Document,
        *,
        enable_ocr: bool,
    ) -> tuple[dict[int, PageContent], list[int], list[str]]:
        """Extract digital pages in batch via pymupdf4llm and selectively OCR scanned pages."""
        digital_indices: list[int] = []
        scanned_indices: list[int] = []
        blank_indices: set[int] = set()

        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            raw_text = sanitize_text(page.get_text("text"))
            has_images = bool(page.get_images(full=False))
            if not raw_text and not has_images:
                blank_indices.add(idx)
            elif len(raw_text) < SCANNED_PAGE_MAX_CHARS and has_images:
                scanned_indices.append(idx)
            else:
                digital_indices.append(idx)

        page_map: dict[int, PageContent] = {
            idx + 1: PageContent(page_number=idx + 1, markdown="", ocr_applied=False) for idx in blank_indices
        }
        ocr_pages: list[int] = []
        warnings: list[str] = []

        if digital_indices:
            page_map.update(self._extract_digital_pages(doc, digital_indices, warnings))

        for idx in scanned_indices:
            page_num = idx + 1
            page = doc.load_page(idx)
            if not enable_ocr or self._ocr_engine is None:
                fallback_text = sanitize_text(page.get_text("text"))
                page_map[page_num] = PageContent(page_number=page_num, markdown=fallback_text, ocr_applied=False)
                continue

            try:
                png_bytes = self._render_page_png(page)
                ocr_text = sanitize_text(self._ocr_engine.extract_text(png_bytes))
                page_map[page_num] = PageContent(page_number=page_num, markdown=ocr_text, ocr_applied=True)
                ocr_pages.append(page_num)
            except Exception as exc:
                logger.warning("Selective OCR failed on page %d: %s", page_num, exc)
                warnings.append(f"OCR failed on page {page_num}; preserved raw text fallback.")
                fallback_text = sanitize_text(page.get_text("text"))
                page_map[page_num] = PageContent(page_number=page_num, markdown=fallback_text, ocr_applied=False)

        return page_map, sorted(ocr_pages), warnings

    def _extract_digital_pages(
        self,
        doc: pymupdf.Document,
        digital_indices: list[int],
        warnings: list[str],
    ) -> dict[int, PageContent]:
        """Extract digital pages to Markdown in a single pymupdf4llm batch call."""
        extracted: dict[int, PageContent] = {}
        try:
            chunks = pymupdf4llm.to_markdown(
                doc,
                pages=digital_indices,
                page_chunks=True,
                use_ocr=False,
                show_progress=False,
            )
            if isinstance(chunks, list) and len(chunks) == len(digital_indices):
                for idx, chunk in zip(digital_indices, chunks, strict=True):
                    page_num = idx + 1
                    markdown = sanitize_text(str(chunk.get("text", "")))
                    extracted[page_num] = PageContent(page_number=page_num, markdown=markdown, ocr_applied=False)
                return extracted
            warnings.append("pymupdf4llm returned mismatched page chunks; fell back to plain PyMuPDF text.")
        except Exception as exc:
            logger.warning("pymupdf4llm batch extraction failed (%s); falling back to PyMuPDF text.", exc)
            warnings.append("pymupdf4llm batch extraction failed; fell back to plain PyMuPDF text.")

        for idx in digital_indices:
            page_num = idx + 1
            text = sanitize_text(doc.load_page(idx).get_text("text"))
            extracted[page_num] = PageContent(page_number=page_num, markdown=text, ocr_applied=False)
        return extracted

    @staticmethod
    def _render_page_png(page: pymupdf.Page) -> bytes:
        """Render a PDF page at bounded DPI and pixel dimensions to prevent OOM."""
        rect = page.rect
        base_scale = OCR_RENDER_DPI / 72.0
        max_side = max(rect.width, rect.height) * base_scale
        scale = (
            base_scale
            if max_side <= OCR_MAX_IMAGE_DIM or max_side == 0
            else OCR_MAX_IMAGE_DIM / max(rect.width, rect.height)
        )
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        return pixmap.tobytes("png")

    def _extract_toc(self, doc: pymupdf.Document, page_count: int) -> tuple[list[tuple[int, str, int]], bool]:
        """Extract native PDF bookmarks or fall back to font-size headings / fixed page groups."""
        valid_native: list[tuple[int, str, int]] = []
        for entry in doc.get_toc(simple=True) or []:
            if len(entry) < 3:
                continue
            level, title, page_num = int(entry[0]), sanitize_text(str(entry[1])), int(entry[2])
            if title and 1 <= page_num <= page_count:
                valid_native.append((max(1, level), title, page_num))

        if valid_native:
            return valid_native, False

        inferred = self._infer_toc_from_fonts(doc)
        if inferred:
            return inferred, True

        return self._build_page_group_toc(page_count), True

    @staticmethod
    def _infer_toc_from_fonts(doc: pymupdf.Document) -> list[tuple[int, str, int]]:
        """Infer headings when PDF bookmarks are absent by detecting font sizes above body median."""
        font_sizes: list[float] = []
        candidates: list[tuple[int, float, str]] = []

        for idx in range(doc.page_count):
            for block in doc.load_page(idx).get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = sanitize_text("".join(str(s.get("text", "")) for s in spans))
                    if not line_text:
                        continue
                    sizes = [float(s.get("size", 0.0)) for s in spans if str(s.get("text", "")).strip()]
                    if not sizes:
                        continue
                    font_sizes.extend(sizes)
                    if 3 <= len(line_text) <= 140 and not line_text.replace(".", "").replace(",", "").isdigit():
                        candidates.append((idx + 1, round(max(sizes), 1), line_text))

        if not font_sizes:
            return []

        heading_threshold = statistics.median(font_sizes) * 1.25
        large_candidates = [(p, sz, txt) for p, sz, txt in candidates if sz >= heading_threshold]
        if not large_candidates:
            return []

        distinct_sizes = sorted({sz for _, sz, _ in large_candidates}, reverse=True)[:3]
        size_to_level = {sz: rank + 1 for rank, sz in enumerate(distinct_sizes)}

        inferred: list[tuple[int, str, int]] = []
        seen_pages: set[int] = set()
        for page_num, sz, title in large_candidates:
            if sz not in size_to_level or page_num in seen_pages:
                continue
            seen_pages.add(page_num)
            inferred.append((size_to_level[sz], title, page_num))
        return inferred

    def _build_page_group_toc(self, page_count: int) -> list[tuple[int, str, int]]:
        """Partition pages into fixed-size ranges when neither bookmarks nor font headings exist."""
        entries: list[tuple[int, str, int]] = []
        for start in range(1, page_count + 1, self._fallback_group_pages):
            end = min(start + self._fallback_group_pages - 1, page_count)
            title = f"Pages {start}-{end}" if start != end else f"Page {start}"
            entries.append((1, title, start))
        return entries

    @staticmethod
    def _assemble_sections(
        raw_toc: list[tuple[int, str, int]],
        page_map: dict[int, PageContent],
        page_count: int,
    ) -> tuple[list[TocEntry], list[ParsedSection]]:
        """Build deduplicated page-partitioned sections while preserving every TOC entry."""
        ordered = sorted(enumerate(raw_toc), key=lambda item: (item[1][2], item[0]))

        # Group entries sharing the same start page so each PDF page belongs to exactly one section
        page_groups: list[tuple[int, list[tuple[int, str]]]] = []
        for _, (level, title, start_page) in ordered:
            if page_groups and page_groups[-1][0] == start_page:
                page_groups[-1][1].append((level, title))
            else:
                page_groups.append((start_page, [(level, title)]))

        if page_groups and page_groups[0][0] > 1:
            page_groups.insert(0, (1, [(1, "Front Matter")]))

        toc_entries: list[TocEntry] = []
        sections: list[ParsedSection] = []
        for group_idx, (start_page, headings) in enumerate(page_groups):
            next_start = page_groups[group_idx + 1][0] if group_idx + 1 < len(page_groups) else page_count + 1
            end_page = max(start_page, next_start - 1)
            section_id = f"sec_{group_idx + 1:03d}"

            section_pages = [
                page_map[p] for p in range(start_page, end_page + 1) if p in page_map and page_map[p].markdown
            ]
            primary_level, primary_title = headings[0]
            if len(headings) > 1:
                primary_title = " — ".join(title for _, title in headings)

            sections.append(
                ParsedSection(
                    section_id=section_id,
                    title=primary_title,
                    level=primary_level,
                    start_page=start_page,
                    end_page=end_page,
                    pages=section_pages,
                )
            )
            for level, title in headings:
                toc_entries.append(
                    TocEntry(
                        section_id=section_id,
                        title=title,
                        level=level,
                        start_page=start_page,
                        end_page=end_page,
                    )
                )

        return toc_entries, sections
