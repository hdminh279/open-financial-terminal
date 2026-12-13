"""Offline unit and security isolation tests for TASK-22.2 & TASK-22.3 document ingestion."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass

import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from backend.ai.embeddings.base import EmbeddingStrategy
from backend.deps import get_document_ingestion_service, override_document_ingestion_service
from backend.main import app
from backend.security import reset_rate_limiters
from backend.services.documents import (
    USER_UPLOADED_COLLECTION,
    DocumentIngestionService,
    DocumentQuotaExceededError,
    DocumentStore,
    PageContent,
    ParsedDocument,
    ParsedSection,
    TocEntry,
    UserDocumentIndexer,
    chunk_parsed_document,
    sanitize_filename,
    validate_doc_id,
)


@dataclass
class _FakeSparseVec:
    indices: list[int]
    values: list[float]


class FakeSparseEngine:
    """Fast deterministic BM25 stub for offline unit tests."""

    def embed(self, texts: list[str]) -> list[_FakeSparseVec]:
        return [_FakeSparseVec(indices=[1, (idx % 97) + 2], values=[1.0, 0.5]) for idx, _ in enumerate(texts)]


class FakeDenseEngine(EmbeddingStrategy):
    """Fast deterministic 4-dim dense embedder supporting hook callbacks for race testing."""

    def __init__(self, *, dim: int = 4, on_batch: object | None = None) -> None:
        self._dim = dim
        self._on_batch = on_batch
        self.batch_calls = 0

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "fake-bge-test"

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        self.batch_calls += 1
        if callable(self._on_batch):
            self._on_batch(self.batch_calls, texts)
        return [[0.25] * self._dim for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.25] * self._dim


def _build_pdf_bytes(pages: list[str], *, encrypt_password: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.set_toc([[1, f"Section {i + 1}", i + 1] for i in range(len(pages))])
    if encrypt_password:
        return doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=encrypt_password,
            owner_pw=encrypt_password,
        )
    return doc.tobytes()


def _make_service(
    *,
    dense_engine: EmbeddingStrategy | None = None,
    max_pages: int = 200,
    max_docs_per_user: int = 5,
    ttl_seconds: int = 24 * 60 * 60,
    dense_batch_size: int = 2,
) -> tuple[DocumentIngestionService, QdrantClient]:
    qdrant_client = QdrantClient(":memory:")
    store = DocumentStore(s3_storage=None, enable_s3=False)
    indexer = UserDocumentIndexer(
        qdrant_client=qdrant_client,
        dense_engine=dense_engine or FakeDenseEngine(),
        sparse_engine=FakeSparseEngine(),
        dense_dim=4,
    )
    service = DocumentIngestionService(
        store=store,
        indexer=indexer,
        max_pages=max_pages,
        max_docs_per_user=max_docs_per_user,
        ttl_seconds=ttl_seconds,
        enable_ocr=False,
        dense_batch_size=dense_batch_size,
    )
    return service, qdrant_client


# ---------------------------------------------------------------------------
# Chunker & Identifier Validation Tests
# ---------------------------------------------------------------------------


def test_chunker_preserves_page_numbers_section_boundaries_and_table_headers() -> None:
    table_rows = "\n".join(f"| Product {i} | ${i * 10}B | +{i}% |" for i in range(1, 25))
    big_table = "| Segment | Revenue | YoY |\n| --- | --- | --- |\n" + table_rows
    parsed = ParsedDocument(
        filename="annual.pdf",
        file_type="pdf",
        sha256="a" * 64,
        page_count=2,
        toc=[
            TocEntry(section_id="sec_001", title="Overview", level=1, start_page=1, end_page=1),
            TocEntry(section_id="sec_002", title="Revenue Table", level=1, start_page=2, end_page=2),
        ],
        sections=[
            ParsedSection(
                section_id="sec_001",
                title="Overview",
                level=1,
                start_page=1,
                end_page=1,
                pages=[PageContent(page_number=1, markdown="Consolidated revenue expanded sharply in FY2024.")],
            ),
            ParsedSection(
                section_id="sec_002",
                title="Revenue Table",
                level=1,
                start_page=2,
                end_page=2,
                pages=[PageContent(page_number=2, markdown=big_table)],
            ),
        ],
    )

    chunks = chunk_parsed_document(
        parsed,
        user_id=str(uuid.uuid4()),
        doc_id=str(uuid.uuid4()),
        expires_at=int(time.time()) + 3600,
        max_tokens=90,
        overlap_tokens=16,
    )

    assert len(chunks) >= 3
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].section_id == "sec_001"
    assert chunks[0].page_number == 1

    table_chunks = [c for c in chunks if c.section_id == "sec_002"]
    assert len(table_chunks) >= 2
    assert all(c.page_number == 2 for c in table_chunks)
    assert all(c.text.startswith("| Segment | Revenue | YoY |\n| --- | --- | --- |") for c in table_chunks)


def test_validate_doc_id_and_sanitize_filename_block_traversal() -> None:
    valid_uuid = str(uuid.uuid4())
    assert validate_doc_id(valid_uuid) == valid_uuid
    assert sanitize_filename("../../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("..\\..\\windows\\report.docx") == "report.docx"

    for bad_id in ("../../sec-gold", "not-a-uuid", "", "12345"):
        with pytest.raises(ValueError):
            validate_doc_id(bad_id)


# ---------------------------------------------------------------------------
# Progressive Indexing, Cancellation, Quota & TTL Lifecycle Tests
# ---------------------------------------------------------------------------


def test_progressive_status_transitions_and_qdrant_vectors() -> None:
    seen_statuses: list[str] = []
    service_ref: list[DocumentIngestionService] = []
    uid = str(uuid.uuid4())
    doc_id_ref: list[str] = []

    def capture_mid_phase(_batch_num: int, _texts: list[str]) -> None:
        m = service_ref[0].get_status(uid, doc_id_ref[0])
        assert m is not None
        seen_statuses.append(m.status)

    service, qdrant = _make_service(dense_engine=FakeDenseEngine(on_batch=capture_mid_phase), dense_batch_size=1)
    service_ref.append(service)

    pdf = _build_pdf_bytes(["Page one revenue notes.", "Page two operating margin analysis."])
    manifest, should_process = service.accept_upload(uid, pdf, "fy24.pdf")
    doc_id_ref.append(manifest.doc_id)

    assert manifest.status == "processing"
    assert should_process is True

    service.process_upload_background(uid, manifest.doc_id, pdf, "fy24.pdf")
    final = service.get_status(uid, manifest.doc_id)

    assert "lexical_ready" in seen_statuses
    assert final is not None and final.status == "ready"
    assert final.page_count == 2
    assert final.chunk_count >= 2

    # Verify both bm25 and dense named vectors exist in user_uploaded_chunks
    points, _ = qdrant.scroll(USER_UPLOADED_COLLECTION, with_vectors=True, limit=10)
    assert len(points) == final.chunk_count
    assert all("bm25" in p.vector and "dense" in p.vector for p in points)

    # Same user uploading identical file deduplicates immediately
    dup_manifest, dup_should_process = service.accept_upload(uid, pdf, "fy24_copy.pdf")
    assert dup_manifest.doc_id == manifest.doc_id
    assert dup_should_process is False


def test_delete_mid_dense_phase_cancels_worker_and_leaves_zero_ghost_vectors() -> None:
    service_ref: list[DocumentIngestionService] = []
    uid = str(uuid.uuid4())
    doc_id_ref: list[str] = []
    deleted_flag = threading.Event()

    def trigger_delete_on_first_batch(batch_num: int, _texts: list[str]) -> None:
        if batch_num == 1 and not deleted_flag.is_set():
            deleted_flag.set()
            assert service_ref[0].delete_document(uid, doc_id_ref[0]) is True

    dense = FakeDenseEngine(on_batch=trigger_delete_on_first_batch)
    service, qdrant = _make_service(dense_engine=dense, dense_batch_size=1)
    service_ref.append(service)

    pdf = _build_pdf_bytes([f"Section {i} financial disclosures." for i in range(1, 5)])
    manifest, _ = service.accept_upload(uid, pdf, "four_pages.pdf")
    doc_id_ref.append(manifest.doc_id)

    service.process_upload_background(uid, manifest.doc_id, pdf, "four_pages.pdf")

    # Worker halted after batch 1 (did not process all 4 batches) and left 0 ghost points
    assert dense.batch_calls == 1
    assert service.get_status(uid, manifest.doc_id) is None
    assert qdrant.count(USER_UPLOADED_COLLECTION).count == 0


def test_background_parse_failure_marks_failed_and_cleans_raw() -> None:
    service, qdrant = _make_service(max_pages=2)
    uid = str(uuid.uuid4())
    over_limit_pdf = _build_pdf_bytes(["P1", "P2", "P3"])

    manifest, _ = service.accept_upload(uid, over_limit_pdf, "long.pdf")
    service.process_upload_background(uid, manifest.doc_id, over_limit_pdf, "long.pdf")

    status_manifest = service.get_status(uid, manifest.doc_id)
    assert status_manifest is not None
    assert status_manifest.status == "failed"
    assert status_manifest.error_message is not None
    assert "exceeding the limit" in status_manifest.error_message
    assert not qdrant.collection_exists(USER_UPLOADED_COLLECTION)


def test_quota_and_ttl_24h_cleanup() -> None:
    service, qdrant = _make_service(max_docs_per_user=2, ttl_seconds=60)
    uid_a = str(uuid.uuid4())
    uid_b = str(uuid.uuid4())
    base_ts = 1_700_000_000

    pdf1 = _build_pdf_bytes(["Doc 1"])
    pdf2 = _build_pdf_bytes(["Doc 2"])
    pdf3 = _build_pdf_bytes(["Doc 3"])

    m1, _ = service.accept_upload(uid_a, pdf1, "d1.pdf", now_ts=base_ts)
    m2, _ = service.accept_upload(uid_a, pdf2, "d2.pdf", now_ts=base_ts + 30)
    service.process_upload_background(uid_a, m1.doc_id, pdf1, "d1.pdf")
    service.process_upload_background(uid_a, m2.doc_id, pdf2, "d2.pdf")

    with pytest.raises(DocumentQuotaExceededError):
        service.accept_upload(uid_a, pdf3, "d3.pdf", now_ts=base_ts + 35)

    # Another user still has independent quota
    mb, _ = service.accept_upload(uid_b, pdf3, "b.pdf", now_ts=base_ts + 35)
    assert mb.owner_user_id == uid_b

    # Advance past m1 expiry (base_ts + 60) but before m2 expiry (base_ts + 90)
    cleaned = service.cleanup_expired_documents(now_ts=base_ts + 65)
    assert cleaned == 1
    assert service.get_status(uid_a, m1.doc_id, now_ts=base_ts + 65) is None
    assert service.get_status(uid_a, m2.doc_id, now_ts=base_ts + 65) is not None
    assert qdrant.count(USER_UPLOADED_COLLECTION).count == 1


# ---------------------------------------------------------------------------
# FastAPI Routes, Cross-User Isolation & Rate-Limit Tests
# ---------------------------------------------------------------------------


def test_api_upload_isolation_delete_and_security_guards() -> None:
    reset_rate_limiters()
    service, qdrant = _make_service()
    app.dependency_overrides[get_document_ingestion_service] = lambda: service
    override_document_ingestion_service(service)

    try:
        client_a = TestClient(app)
        client_b = TestClient(app)
        pdf = _build_pdf_bytes(["Apple FY2024 revenue notes."])

        # Upload by User A -> 202 Accepted
        resp = client_a.post(
            "/api/documents/upload",
            files={"file": ("../../../secret_path/report.pdf", pdf, "application/pdf")},
        )
        assert resp.status_code == 202
        body = resp.json()
        doc_id = body["doc_id"]
        assert body["filename"] == "report.pdf"
        assert "cfi_uid" in resp.cookies

        # Status & List for User A -> ready
        status_resp = client_a.get(f"/api/documents/{doc_id}/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["status"] == "ready"

        list_resp = client_a.get("/api/documents")
        assert list_resp.status_code == 200
        assert list_resp.json()["total"] == 1

        # Cross-user isolation: User B gets 404 on User A's doc_id (read & delete)
        assert client_b.get(f"/api/documents/{doc_id}/status").status_code == 404
        assert client_b.delete(f"/api/documents/{doc_id}").status_code == 404
        assert client_a.get(f"/api/documents/{doc_id}/status").status_code == 200

        # Invalid doc_id -> 400 Bad Request; spoofed extension -> 415 Unsupported Media Type
        assert client_a.get("/api/documents/not-a-valid-uuid/status").status_code == 400
        bad_file = client_a.post(
            "/api/documents/upload",
            files={"file": ("spoof.pdf", b"plain text masquerading as pdf", "application/pdf")},
        )
        assert bad_file.status_code == 415

        # Owner 2-way delete -> 200 and cleans Qdrant + store
        del_resp = client_a.delete(f"/api/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"deleted": True, "doc_id": doc_id}
        assert client_a.get(f"/api/documents/{doc_id}/status").status_code == 404
        assert qdrant.count(USER_UPLOADED_COLLECTION).count == 0
    finally:
        app.dependency_overrides.pop(get_document_ingestion_service, None)
        override_document_ingestion_service(None)
        reset_rate_limiters()


def test_upload_endpoint_enforces_dedicated_rate_limit() -> None:
    reset_rate_limiters()
    service, _ = _make_service()
    app.dependency_overrides[get_document_ingestion_service] = lambda: service
    override_document_ingestion_service(service)

    try:
        client = TestClient(app)
        statuses: list[int] = []
        for idx in range(5):
            r = client.post(
                "/api/documents/upload",
                files={"file": (f"f{idx}.pdf", b"not-a-pdf", "application/pdf")},
            )
            statuses.append(r.status_code)
        # Default burst is 3 -> first 3 reach route (415), remaining blocked with 429
        assert statuses[:3] == [415, 415, 415]
        assert 429 in statuses[3:]
    finally:
        app.dependency_overrides.pop(get_document_ingestion_service, None)
        override_document_ingestion_service(None)
        reset_rate_limiters()
