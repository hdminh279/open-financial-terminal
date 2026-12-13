"""Offline unit and security tests for Strategy/Factory document parsers and selective OCR."""

from __future__ import annotations

import io
import zipfile

import docx
import pymupdf
import pytest
from PIL import Image

from backend.services.documents import (
    DocumentParseError,
    DocumentParserFactory,
    DocumentTooLargeError,
    DocxParserStrategy,
    PageLimitExceededError,
    ParsedDocument,
    PyMuPDFParserStrategy,
    UnsupportedDocumentError,
)


class MockOCREngine:
    """Deterministic in-memory OCR stub for fast offline tests."""

    def __init__(self, text: str = "Scanned Revenue Table: $42.5B", *, fail_on_call: int | None = None) -> None:
        self.text = text
        self.fail_on_call = fail_on_call
        self.calls: list[bytes] = []

    def extract_text(self, image_bytes: bytes) -> str:
        self.calls.append(image_bytes)
        if self.fail_on_call is not None and len(self.calls) == self.fail_on_call:
            raise RuntimeError("Simulated ONNX runtime failure")
        return self.text


def _make_png_bytes(width: int = 200, height: int = 120, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _build_digital_pdf(
    pages: list[str],
    *,
    toc: list[list[object]] | None = None,
    encrypt_password: str | None = None,
) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    if toc is not None:
        doc.set_toc(toc)

    if encrypt_password:
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=encrypt_password,
            owner_pw=encrypt_password,
        )
    return doc.tobytes()


def _build_mixed_scanned_pdf() -> bytes:
    """Build 3-page PDF: page 1 digital text, page 2 scanned image only, page 3 completely blank."""
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Executive Summary: Annual revenue reached $120 billion with strong operating margin.",
        fontsize=11,
    )

    p2 = doc.new_page()
    p2.insert_image(pymupdf.Rect(50, 50, 400, 300), stream=_make_png_bytes(300, 200))

    doc.new_page()  # Page 3: blank
    doc.set_toc([[1, "Summary", 1], [1, "Scanned Appendix", 2]])
    return doc.tobytes()


def _build_font_heading_pdf() -> bytes:
    """Build 2-page PDF without bookmarks, relying on larger font size headings."""
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text((72, 72), "Chapter 1 Financial Overview", fontsize=20)
    p1.insert_text((72, 110), "Body line one explaining consolidated revenue growth across regions.", fontsize=10)
    p1.insert_text((72, 130), "Body line two detailing cash flows from operating activities.", fontsize=10)

    p2 = doc.new_page()
    p2.insert_text((72, 72), "Chapter 2 Risk Factors", fontsize=20)
    p2.insert_text((72, 110), "Supply chain concentration and currency volatility remain key risks.", fontsize=10)
    p2.insert_text((72, 130), "Regulatory scrutiny may impact international operations.", fontsize=10)

    return doc.tobytes()


def _build_docx_bytes(
    *,
    include_headings: bool = True,
    include_table: bool = True,
    image_dims: list[tuple[int, int]] | None = None,
) -> bytes:
    doc = docx.Document()
    if include_headings:
        doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph("Total consolidated revenue grew 15% year over year.")

    if include_table:
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Metric"
        table.cell(0, 1).text = "FY2024"
        table.cell(1, 0).text = "Revenue"
        table.cell(1, 1).text = "$391.0B"

    if include_headings:
        doc.add_heading("Segment Breakdown", level=2)
    doc.add_paragraph("Services segment achieved record gross margin.")

    if image_dims:
        for width, height in image_dims:
            doc.add_picture(io.BytesIO(_make_png_bytes(width, height)))

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Factory & Magic-Byte Security Tests
# ---------------------------------------------------------------------------


def test_factory_detects_pdf_and_docx_by_magic_bytes() -> None:
    pdf_bytes = _build_digital_pdf(["Hello PDF"])
    docx_bytes = _build_docx_bytes()

    assert DocumentParserFactory.detect_file_type(pdf_bytes, "renamed.bin") == "pdf"
    assert DocumentParserFactory.detect_file_type(docx_bytes, "renamed.bin") == "docx"

    mock_ocr = MockOCREngine()
    assert isinstance(DocumentParserFactory.create(pdf_bytes, "a.pdf", ocr_engine=mock_ocr), PyMuPDFParserStrategy)
    assert isinstance(DocumentParserFactory.create(docx_bytes, "b.docx", ocr_engine=mock_ocr), DocxParserStrategy)


def test_factory_rejects_spoofed_extension_and_generic_zip() -> None:
    with pytest.raises(UnsupportedDocumentError):
        DocumentParserFactory.create(b"MZ_FAKE_EXECUTABLE_PAYLOAD", "fake_report.pdf")

    generic_zip = io.BytesIO()
    with zipfile.ZipFile(generic_zip, "w") as zf:
        zf.writestr("xl/workbook.xml", "<workbook/>")

    with pytest.raises(UnsupportedDocumentError):
        DocumentParserFactory.create(generic_zip.getvalue(), "actually_xlsx.docx")


def test_factory_rejects_empty_and_oversized_payloads() -> None:
    with pytest.raises(DocumentParseError):
        DocumentParserFactory.create(b"", "empty.pdf")

    pdf_bytes = _build_digital_pdf(["Small PDF"])
    with pytest.raises(DocumentTooLargeError):
        DocumentParserFactory.create(pdf_bytes, "big.pdf", max_bytes=16)


# ---------------------------------------------------------------------------
# PyMuPDFParserStrategy Tests
# ---------------------------------------------------------------------------


def test_pdf_native_toc_preserves_exact_page_numbers_and_json_roundtrip() -> None:
    pdf_bytes = _build_digital_pdf(
        [
            "Page 1 introduction text with\u200b hidden zero-width chars.",
            "Page 2 detailed financial discussion inside section one.",
            "Page 3 risk factors section content.",
        ],
        toc=[[1, "Part I Overview", 1], [1, "Part II Risks", 3]],
    )
    mock_ocr = MockOCREngine()
    parser = DocumentParserFactory.create(pdf_bytes, "annual.pdf", ocr_engine=mock_ocr)
    result = parser.parse(pdf_bytes, "annual.pdf", max_pages=200, enable_ocr=True)

    assert result.file_type == "pdf"
    assert result.page_count == 3
    assert result.used_toc_fallback is False
    assert result.ocr_pages == []
    assert mock_ocr.calls == []
    assert len(result.sections) == 2

    sec1, sec2 = result.sections
    assert sec1.section_id == "sec_001"
    assert (sec1.start_page, sec1.end_page) == (1, 2)
    assert [p.page_number for p in sec1.pages] == [1, 2]
    assert "\u200b" not in sec1.content
    assert "Page 2 detailed financial discussion" in sec1.content

    assert sec2.section_id == "sec_002"
    assert (sec2.start_page, sec2.end_page) == (3, 3)
    assert [p.page_number for p in sec2.pages] == [3]

    # Verify lossless JSON serialization for TASK-22.2 MinIO storage
    restored = ParsedDocument.model_validate_json(result.model_dump_json())
    assert restored == result


def test_pdf_same_start_page_toc_deduplicates_pages_and_keeps_valid_section_ids() -> None:
    pdf_bytes = _build_digital_pdf(
        ["Page 1 shared heading content", "Page 2 continuation", "Page 3 next section"],
        toc=[[1, "Part I", 1], [2, "Item 1. Business", 1], [2, "Item 2. Properties", 3]],
    )
    parser = PyMuPDFParserStrategy(ocr_engine=MockOCREngine())
    result = parser.parse(pdf_bytes, "overlap.pdf")

    section_ids = {s.section_id for s in result.sections}
    assert all(entry.section_id in section_ids for entry in result.toc)
    assert len(result.toc) == 3
    assert len(result.sections) == 2

    all_page_numbers = [p.page_number for sec in result.sections for p in sec.pages]
    assert all_page_numbers == [1, 2, 3]


def test_pdf_selective_ocr_runs_only_on_scanned_page_and_skips_blank() -> None:
    pdf_bytes = _build_mixed_scanned_pdf()
    mock_ocr = MockOCREngine(text="OCR Table Total Assets 500B")
    parser = PyMuPDFParserStrategy(ocr_engine=mock_ocr)

    result = parser.parse(pdf_bytes, "mixed.pdf", enable_ocr=True)
    assert result.ocr_pages == [2]
    assert len(mock_ocr.calls) == 1
    assert any("OCR Table Total Assets 500B" in s.content for s in result.sections)

    # Blank page 3 should not produce an empty page block
    all_page_numbers = [p.page_number for s in result.sections for p in s.pages]
    assert 3 not in all_page_numbers


def test_pdf_ocr_disabled_skips_ocr_calls() -> None:
    pdf_bytes = _build_mixed_scanned_pdf()
    mock_ocr = MockOCREngine()
    parser = PyMuPDFParserStrategy(ocr_engine=mock_ocr)

    result = parser.parse(pdf_bytes, "mixed.pdf", enable_ocr=False)
    assert result.ocr_pages == []
    assert mock_ocr.calls == []


def test_pdf_ocr_failure_degrades_gracefully_per_page() -> None:
    pdf_bytes = _build_mixed_scanned_pdf()
    failing_ocr = MockOCREngine(fail_on_call=1)
    parser = PyMuPDFParserStrategy(ocr_engine=failing_ocr)

    result = parser.parse(pdf_bytes, "mixed.pdf", enable_ocr=True)
    assert result.ocr_pages == []
    assert any("OCR failed on page 2" in w for w in result.warnings)
    assert any("Annual revenue reached $120 billion" in s.content for s in result.sections)


def test_pdf_toc_fallback_infers_font_headings() -> None:
    pdf_bytes = _build_font_heading_pdf()
    parser = PyMuPDFParserStrategy(ocr_engine=MockOCREngine())
    result = parser.parse(pdf_bytes, "no_bookmarks.pdf")

    assert result.used_toc_fallback is True
    titles = [entry.title for entry in result.toc]
    assert any("Chapter 1 Financial Overview" in t for t in titles)
    assert any("Chapter 2 Risk Factors" in t for t in titles)


def test_pdf_toc_fallback_groups_fixed_pages_when_no_headings_exist() -> None:
    pdf_bytes = _build_digital_pdf([f"Plain uniform body text on page {i}" for i in range(1, 6)])
    parser = PyMuPDFParserStrategy(ocr_engine=MockOCREngine(), fallback_group_pages=2)
    result = parser.parse(pdf_bytes, "uniform.pdf")

    assert result.used_toc_fallback is True
    assert [(s.title, s.start_page, s.end_page) for s in result.sections] == [
        ("Pages 1-2", 1, 2),
        ("Pages 3-4", 3, 4),
        ("Page 5", 5, 5),
    ]


def test_pdf_rejects_encrypted_corrupt_and_over_page_limit() -> None:
    parser = PyMuPDFParserStrategy(ocr_engine=MockOCREngine())

    encrypted = _build_digital_pdf(["Secret"], encrypt_password="secret")
    with pytest.raises(DocumentParseError, match="Password-protected"):
        parser.parse(encrypted, "locked.pdf")

    with pytest.raises(DocumentParseError, match="corrupted"):
        parser.parse(b"%PDF-1.7\nthis is corrupted garbage", "broken.pdf")

    three_pages = _build_digital_pdf(["P1", "P2", "P3"])
    with pytest.raises(PageLimitExceededError):
        parser.parse(three_pages, "too_long.pdf", max_pages=2)


# ---------------------------------------------------------------------------
# DocxParserStrategy Tests
# ---------------------------------------------------------------------------


def test_docx_parses_headings_tables_and_selective_embedded_image_ocr() -> None:
    # Include one tiny 32x32 icon (must be skipped) and one 240x160 chart image (must be OCR'd)
    docx_bytes = _build_docx_bytes(include_headings=True, include_table=True, image_dims=[(32, 32), (240, 160)])
    mock_ocr = MockOCREngine(text="Chart Q4 Revenue: $95B")
    parser = DocumentParserFactory.create(docx_bytes, "report.docx", ocr_engine=mock_ocr)

    result = parser.parse(docx_bytes, "report.docx", enable_ocr=True)
    assert result.file_type == "docx"
    assert result.page_count is None
    assert result.used_toc_fallback is False
    assert [(t.title, t.level) for t in result.toc] == [
        ("Executive Summary", 1),
        ("Segment Breakdown", 2),
    ]
    assert "| Metric | FY2024 |" in result.sections[0].content
    assert "| Revenue | $391.0B |" in result.sections[0].content
    assert len(mock_ocr.calls) == 1
    assert "[Image OCR]\nChart Q4 Revenue: $95B" in result.sections[1].content
    assert result.sections[1].pages[0].page_number is None
    assert result.sections[1].pages[0].ocr_applied is True


def test_docx_without_headings_triggers_toc_fallback() -> None:
    docx_bytes = _build_docx_bytes(include_headings=False, include_table=False)
    parser = DocxParserStrategy(ocr_engine=MockOCREngine())
    result = parser.parse(docx_bytes, "plain.docx")

    assert result.used_toc_fallback is True
    assert len(result.sections) == 1
    assert result.sections[0].title == "Document Body"
    assert "Total consolidated revenue grew 15%" in result.sections[0].content


def test_docx_blocks_zip_bomb_and_path_traversal(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build a small valid-looking archive with a path traversal entry
    traversal_buf = io.BytesIO()
    with zipfile.ZipFile(traversal_buf, "w") as zf:
        zf.writestr("word/document.xml", "<w:document/>")
        zf.writestr("../escape.txt", "bad")

    parser = DocxParserStrategy(ocr_engine=MockOCREngine())
    with pytest.raises(DocumentParseError, match="unsafe archive path"):
        parser.parse(traversal_buf.getvalue(), "evil.docx")

    # Test Zip Bomb threshold by lowering the module constant in-test so memory stays tiny
    import backend.services.documents.docx_parser as docx_parser_mod

    monkeypatch.setattr(docx_parser_mod, "DOCX_MAX_UNCOMPRESSED_BYTES", 1024)
    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "A" * 50_000)

    with pytest.raises(DocumentTooLargeError, match="uncompressed size"):
        parser.parse(bomb_buf.getvalue(), "bomb.docx")
