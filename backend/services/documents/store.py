"""Multi-tenant document storage and manifest repository on MinIO (cfi-app-state)."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.core.security import validate_user_id
from backend.core.storage.s3_storage import S3Storage
from backend.services.documents.contracts import ParsedDocument

logger = logging.getLogger(__name__)

APP_STATE_BUCKET = "cfi-app-state"
UPLOADS_PREFIX = "uploads"
MAX_ACTIVE_DOCS_PER_USER = 5
DEFAULT_TTL_SECONDS = 24 * 60 * 60

_DOC_ID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

DocumentStatus = Literal["processing", "lexical_ready", "ready", "failed"]


def validate_doc_id(doc_id: str) -> str:
    """Validate that doc_id is a strict lowercase UUIDv4 string (blocks path traversal)."""
    cleaned = (doc_id or "").strip().lower()
    if not _DOC_ID_RE.match(cleaned):
        raise ValueError("Invalid doc_id format; expected a valid UUIDv4.")
    return cleaned


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal segments and control characters from an uploaded filename."""
    raw = (filename or "").replace("\\", "/")
    base = Path(raw).name
    cleaned = _CONTROL_CHARS_RE.sub("", base).strip()
    if not cleaned or cleaned in (".", ".."):
        return "document.bin"
    return cleaned[:255]


class DocumentManifest(BaseModel):
    """Lightweight status, ownership, and TTL ledger stored at manifest.json."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    owner_user_id: str
    filename: str
    file_type: Literal["pdf", "docx"]
    sha256: str
    size_bytes: int = Field(ge=0)
    status: DocumentStatus
    page_count: int | None = None
    section_count: int = 0
    chunk_count: int = 0
    used_toc_fallback: bool = False
    ocr_pages: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_message: str | None = None
    created_at: int
    expires_at: int


class DocumentStore:
    """Persists per-user uploaded documents and manifests in MinIO with in-memory fallback."""

    def __init__(
        self,
        s3_storage: S3Storage | None = None,
        *,
        bucket: str = APP_STATE_BUCKET,
        enable_s3: bool | None = None,
    ) -> None:
        env_enabled = os.getenv("ENABLE_S3_DOCUMENTS", "true").lower() not in ("0", "false", "no")
        self._use_s3 = (env_enabled if enable_s3 is None else enable_s3) and s3_storage is not None
        self._s3 = s3_storage if self._use_s3 else None
        self._bucket = bucket
        self._lock = threading.RLock()
        self._memory: dict[str, bytes] = {}

    def _prefix(self, user_id: str, doc_id: str) -> str:
        uid = validate_user_id(user_id)
        did = validate_doc_id(doc_id)
        return f"{UPLOADS_PREFIX}/{uid}/{did}/"

    def _put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        with self._lock:
            self._memory[key] = data
            if self._s3 is not None:
                try:
                    self._s3.upload_bytes(self._bucket, key, data, content_type=content_type)
                except Exception as exc:
                    logger.warning("MinIO upload failed for '%s'; retained in memory fallback: %s", key, exc)

    def _get_bytes(self, key: str) -> bytes | None:
        with self._lock:
            if key in self._memory:
                return self._memory[key]
        if self._s3 is not None:
            try:
                if not self._s3.object_exists(self._bucket, key):
                    return None
                data = self._s3.download_bytes(self._bucket, key)
                with self._lock:
                    self._memory[key] = data
                return data
            except Exception as exc:
                logger.warning("MinIO download failed for '%s': %s", key, exc)
        return None

    def _list_keys(self, prefix: str) -> list[str]:
        keys: set[str] = set()
        with self._lock:
            keys.update(k for k in self._memory if k.startswith(prefix))
        if self._s3 is not None:
            try:
                keys.update(self._s3.list_objects(self._bucket, prefix=prefix))
            except Exception as exc:
                logger.warning("MinIO list failed for prefix '%s': %s", prefix, exc)
        return sorted(keys)

    def save_manifest(self, manifest: DocumentManifest) -> None:
        """Persist document manifest JSON under the owner's isolated prefix."""
        key = f"{self._prefix(manifest.owner_user_id, manifest.doc_id)}manifest.json"
        self._put_bytes(key, manifest.model_dump_json().encode("utf-8"), content_type="application/json")

    def get_manifest(self, user_id: str, doc_id: str) -> DocumentManifest | None:
        """Load manifest only if it exists under user_id and matches owner_user_id."""
        uid = validate_user_id(user_id)
        did = validate_doc_id(doc_id)
        raw = self._get_bytes(f"{UPLOADS_PREFIX}/{uid}/{did}/manifest.json")
        if raw is None:
            return None
        try:
            manifest = DocumentManifest.model_validate_json(raw.decode("utf-8"))
        except Exception as exc:
            logger.warning("Corrupt manifest for user=%s doc=%s: %s", uid, did, exc)
            return None
        if manifest.owner_user_id != uid or manifest.doc_id != did:
            return None
        return manifest

    def list_manifests(
        self,
        user_id: str,
        *,
        include_expired: bool = False,
        now_ts: int | None = None,
    ) -> list[DocumentManifest]:
        """List all manifests owned by user_id, ordered newest first."""
        uid = validate_user_id(user_id)
        now = int(time.time()) if now_ts is None else now_ts
        prefix = f"{UPLOADS_PREFIX}/{uid}/"
        manifests: list[DocumentManifest] = []
        for key in self._list_keys(prefix):
            if not key.endswith("/manifest.json"):
                continue
            raw = self._get_bytes(key)
            if raw is None:
                continue
            try:
                manifest = DocumentManifest.model_validate_json(raw.decode("utf-8"))
            except Exception:
                continue
            if manifest.owner_user_id != uid:
                continue
            if not include_expired and manifest.expires_at <= now:
                continue
            manifests.append(manifest)
        manifests.sort(key=lambda m: m.created_at, reverse=True)
        return manifests

    def count_active_documents(self, user_id: str, *, now_ts: int | None = None) -> int:
        """Count non-expired, non-failed documents owned by user_id for quota enforcement."""
        manifests = self.list_manifests(user_id, include_expired=False, now_ts=now_ts)
        return sum(1 for m in manifests if m.status != "failed")

    def find_by_sha256(self, user_id: str, sha256: str, *, now_ts: int | None = None) -> DocumentManifest | None:
        """Find an existing non-expired, non-failed document with the same SHA-256 for user_id."""
        for manifest in self.list_manifests(user_id, include_expired=False, now_ts=now_ts):
            if manifest.sha256 == sha256 and manifest.status != "failed":
                return manifest
        return None

    def save_raw(self, user_id: str, doc_id: str, file_type: Literal["pdf", "docx"], data: bytes) -> None:
        """Store raw uploaded binary under fixed raw.{pdf|docx} key."""
        content_type = (
            "application/pdf"
            if file_type == "pdf"
            else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        key = f"{self._prefix(user_id, doc_id)}raw.{file_type}"
        self._put_bytes(key, data, content_type=content_type)

    def delete_raw(self, user_id: str, doc_id: str, file_type: Literal["pdf", "docx"]) -> None:
        """Remove raw binary object (e.g., when background parsing fails)."""
        key = f"{self._prefix(user_id, doc_id)}raw.{file_type}"
        with self._lock:
            self._memory.pop(key, None)
        if self._s3 is not None:
            try:
                self._s3.delete_object(self._bucket, key)
            except Exception as exc:
                logger.warning("MinIO delete failed for '%s': %s", key, exc)

    def save_parsed_document(self, user_id: str, doc_id: str, parsed_doc: ParsedDocument) -> None:
        """Persist ParsedDocument JSON for Day 23 Map-Reduce and TOC Drill-Down."""
        key = f"{self._prefix(user_id, doc_id)}parsed_sections.json"
        self._put_bytes(key, parsed_doc.model_dump_json().encode("utf-8"), content_type="application/json")

    def load_parsed_document(self, user_id: str, doc_id: str) -> ParsedDocument | None:
        """Load persisted ParsedDocument for an owned doc_id."""
        key = f"{self._prefix(user_id, doc_id)}parsed_sections.json"
        raw = self._get_bytes(key)
        if raw is None:
            return None
        try:
            return ParsedDocument.model_validate_json(raw.decode("utf-8"))
        except Exception as exc:
            logger.warning("Corrupt parsed_sections.json for key '%s': %s", key, exc)
            return None

    def save_section_summaries(self, user_id: str, doc_id: str, summaries: dict[str, str]) -> None:
        """Persist section summary cache JSON for Day 23 Map-Reduce reuse."""
        key = f"{self._prefix(user_id, doc_id)}section_summaries.json"
        payload = json.dumps(summaries, ensure_ascii=False).encode("utf-8")
        self._put_bytes(key, payload, content_type="application/json")

    def load_section_summaries(self, user_id: str, doc_id: str) -> dict[str, str] | None:
        """Load cached section summaries if available."""
        key = f"{self._prefix(user_id, doc_id)}section_summaries.json"
        raw = self._get_bytes(key)
        if raw is None:
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def delete_document_prefix(self, user_id: str, doc_id: str) -> bool:
        """Delete all stored objects under uploads/{user_id}/{doc_id}/."""
        prefix = self._prefix(user_id, doc_id)
        keys = self._list_keys(prefix)
        if not keys:
            return False
        with self._lock:
            for key in keys:
                self._memory.pop(key, None)
        if self._s3 is not None:
            for key in keys:
                try:
                    self._s3.delete_object(self._bucket, key)
                except Exception as exc:
                    logger.warning("MinIO delete failed for '%s': %s", key, exc)
        return True

    def list_expired_manifests(self, *, now_ts: int | None = None) -> list[DocumentManifest]:
        """Scan uploads/ across all users and return manifests past their TTL."""
        now = int(time.time()) if now_ts is None else now_ts
        expired: list[DocumentManifest] = []
        for key in self._list_keys(f"{UPLOADS_PREFIX}/"):
            if not key.endswith("/manifest.json"):
                continue
            raw = self._get_bytes(key)
            if raw is None:
                continue
            try:
                manifest = DocumentManifest.model_validate_json(raw.decode("utf-8"))
            except Exception:
                continue
            if manifest.expires_at <= now:
                expired.append(manifest)
        return expired
