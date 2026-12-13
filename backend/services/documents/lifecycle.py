"""End-to-end uploaded document lifecycle orchestrator (async upload, cancel-safe delete, TTL cleanup)."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid

from backend.core.security import validate_user_id
from backend.services.documents.chunker import chunk_parsed_document
from backend.services.documents.contracts import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_PAGES,
    DocumentParseError,
    DocumentTooLargeError,
)
from backend.services.documents.factory import DocumentParserFactory
from backend.services.documents.indexer import DEFAULT_DENSE_BATCH_SIZE, UserDocumentIndexer
from backend.services.documents.ocr import OCREngine
from backend.services.documents.store import (
    DEFAULT_TTL_SECONDS,
    MAX_ACTIVE_DOCS_PER_USER,
    DocumentManifest,
    DocumentStore,
    sanitize_filename,
    validate_doc_id,
)

logger = logging.getLogger(__name__)


class DocumentQuotaExceededError(DocumentParseError):
    """Raised when a user already owns the maximum allowed number of active documents."""


class DocumentIngestionService:
    """Coordinates upload validation, progressive background indexing, 2-way deletion, and TTL cleanup."""

    def __init__(
        self,
        store: DocumentStore,
        indexer: UserDocumentIndexer,
        *,
        ocr_engine: OCREngine | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_pages: int = DEFAULT_MAX_PAGES,
        max_docs_per_user: int = MAX_ACTIVE_DOCS_PER_USER,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        enable_ocr: bool = True,
        dense_batch_size: int = DEFAULT_DENSE_BATCH_SIZE,
    ) -> None:
        self._store = store
        self._indexer = indexer
        self._ocr_engine = ocr_engine
        self._max_bytes = max_bytes
        self._max_pages = max_pages
        self._max_docs_per_user = max_docs_per_user
        self._ttl_seconds = ttl_seconds
        self._enable_ocr = enable_ocr
        self._dense_batch_size = dense_batch_size
        self._cancel_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}

    @property
    def store(self) -> DocumentStore:
        """Expose underlying DocumentStore for Day 23 retrieval and Map-Reduce cache access."""
        return self._store

    @property
    def indexer(self) -> UserDocumentIndexer:
        """Expose underlying UserDocumentIndexer."""
        return self._indexer

    def _register_cancel_event(self, doc_id: str) -> threading.Event:
        with self._cancel_lock:
            event = threading.Event()
            self._cancel_events[doc_id] = event
            return event

    def _signal_cancel(self, doc_id: str) -> None:
        with self._cancel_lock:
            event = self._cancel_events.get(doc_id)
            if event is not None:
                event.set()

    def _clear_cancel_event(self, doc_id: str) -> None:
        with self._cancel_lock:
            self._cancel_events.pop(doc_id, None)

    def accept_upload(
        self,
        user_id: str,
        data: bytes,
        filename: str,
        *,
        now_ts: int | None = None,
    ) -> tuple[DocumentManifest, bool]:
        """Synchronously validate size, magic bytes, dedup, and quota, then persist initial processing state.

        Returns:
            Tuple of (manifest, should_enqueue_background).
        """
        uid = validate_user_id(user_id)
        safe_name = sanitize_filename(filename)

        if not data:
            raise DocumentParseError(f"Uploaded document '{safe_name}' is empty.")
        if len(data) > self._max_bytes:
            raise DocumentTooLargeError(
                f"Document '{safe_name}' size ({len(data)} bytes) exceeds limit of {self._max_bytes} bytes."
            )

        file_type = DocumentParserFactory.detect_file_type(data, safe_name)
        now = int(time.time()) if now_ts is None else now_ts
        sha256 = hashlib.sha256(data).hexdigest()

        existing = self._store.find_by_sha256(uid, sha256, now_ts=now)
        if existing is not None:
            return existing, False

        active_count = self._store.count_active_documents(uid, now_ts=now)
        if active_count >= self._max_docs_per_user:
            raise DocumentQuotaExceededError(
                f"Active document limit reached ({self._max_docs_per_user} files per user). "
                "Delete an existing document before uploading another."
            )

        doc_id = str(uuid.uuid4())
        manifest = DocumentManifest(
            doc_id=doc_id,
            owner_user_id=uid,
            filename=safe_name,
            file_type=file_type,
            sha256=sha256,
            size_bytes=len(data),
            status="processing",
            created_at=now,
            expires_at=now + self._ttl_seconds,
        )
        self._register_cancel_event(doc_id)
        self._store.save_raw(uid, doc_id, file_type, data)
        self._store.save_manifest(manifest)
        return manifest, True

    def process_upload_background(
        self,
        user_id: str,
        doc_id: str,
        data: bytes,
        filename: str,
    ) -> None:
        """Background worker: parse -> persist sections -> Phase 1 BM25 -> Phase 2 batched Dense BGE."""
        uid = validate_user_id(user_id)
        did = validate_doc_id(doc_id)
        safe_name = sanitize_filename(filename)

        with self._cancel_lock:
            cancel_event = self._cancel_events.get(did) or threading.Event()
            self._cancel_events[did] = cancel_event

        manifest = self._store.get_manifest(uid, did)
        if manifest is None or cancel_event.is_set():
            self._clear_cancel_event(did)
            return

        try:
            parser = DocumentParserFactory.create(
                data,
                safe_name,
                max_bytes=self._max_bytes,
                ocr_engine=self._ocr_engine,
            )
            parsed_doc = parser.parse(data, safe_name, max_pages=self._max_pages, enable_ocr=self._enable_ocr)

            if cancel_event.is_set():
                return

            self._store.save_parsed_document(uid, did, parsed_doc)
            chunks = chunk_parsed_document(
                parsed_doc,
                user_id=uid,
                doc_id=did,
                expires_at=manifest.expires_at,
            )

            lexical_ok = self._indexer.index_lexical(chunks, cancel_event=cancel_event)
            if not lexical_ok or cancel_event.is_set():
                return

            lexical_manifest = manifest.model_copy(
                update={
                    "status": "lexical_ready",
                    "page_count": parsed_doc.page_count,
                    "section_count": len(parsed_doc.sections),
                    "chunk_count": len(chunks),
                    "used_toc_fallback": parsed_doc.used_toc_fallback,
                    "ocr_pages": parsed_doc.ocr_pages,
                    "warnings": parsed_doc.warnings,
                }
            )
            self._store.save_manifest(lexical_manifest)

            dense_ok = self._indexer.index_dense(
                chunks,
                batch_size=self._dense_batch_size,
                cancel_event=cancel_event,
            )
            if not dense_ok or cancel_event.is_set():
                return

            ready_manifest = lexical_manifest.model_copy(update={"status": "ready"})
            self._store.save_manifest(ready_manifest)
        except DocumentParseError as exc:
            logger.warning("Document parse failed for user=%s doc=%s: %s", uid, did, exc)
            self._mark_failed(manifest, str(exc))
        except Exception as exc:
            logger.error("Unexpected document processing error for user=%s doc=%s: %s", uid, did, exc, exc_info=exc)
            self._mark_failed(manifest, "Document processing failed unexpectedly. Please try uploading again.")
        finally:
            self._clear_cancel_event(did)

    def _mark_failed(self, manifest: DocumentManifest, error_message: str) -> None:
        self._store.delete_raw(manifest.owner_user_id, manifest.doc_id, manifest.file_type)
        try:
            self._indexer.delete_document(manifest.owner_user_id, manifest.doc_id)
        except Exception as exc:
            logger.warning("Cleanup of partial Qdrant points failed for doc=%s: %s", manifest.doc_id, exc)
        failed_manifest = manifest.model_copy(update={"status": "failed", "error_message": error_message})
        self._store.save_manifest(failed_manifest)

    def list_documents(self, user_id: str, *, now_ts: int | None = None) -> list[DocumentManifest]:
        """Return all non-expired document manifests owned by user_id."""
        return self._store.list_manifests(user_id, include_expired=False, now_ts=now_ts)

    def get_status(self, user_id: str, doc_id: str, *, now_ts: int | None = None) -> DocumentManifest | None:
        """Return manifest if owned by user_id and not expired; None otherwise."""
        manifest = self._store.get_manifest(user_id, doc_id)
        if manifest is None:
            return None
        now = int(time.time()) if now_ts is None else now_ts
        if manifest.expires_at <= now:
            return None
        return manifest

    def delete_document(self, user_id: str, doc_id: str) -> bool:
        """Cancel any active worker and perform 2-way deletion across Qdrant and MinIO for the owner."""
        uid = validate_user_id(user_id)
        did = validate_doc_id(doc_id)
        manifest = self._store.get_manifest(uid, did)
        if manifest is None:
            return False

        self._signal_cancel(did)
        try:
            self._indexer.delete_document(uid, did)
        except Exception as exc:
            logger.warning("Qdrant deletion failed for user=%s doc=%s: %s", uid, did, exc)
        self._store.delete_document_prefix(uid, did)
        return True

    def cleanup_expired_documents(self, *, now_ts: int | None = None) -> int:
        """Purge all expired documents across Qdrant and MinIO and return the number cleaned."""
        now = int(time.time()) if now_ts is None else now_ts
        expired = self._store.list_expired_manifests(now_ts=now)
        cleaned = 0
        for manifest in expired:
            self._signal_cancel(manifest.doc_id)
            try:
                self._indexer.delete_document(manifest.owner_user_id, manifest.doc_id)
            except Exception as exc:
                logger.warning("Expired Qdrant delete failed for doc=%s: %s", manifest.doc_id, exc)
            if self._store.delete_document_prefix(manifest.owner_user_id, manifest.doc_id):
                cleaned += 1

        try:
            self._indexer.delete_expired(now_ts=now)
        except Exception as exc:
            logger.warning("Expired Qdrant sweep failed: %s", exc)
        return cleaned
