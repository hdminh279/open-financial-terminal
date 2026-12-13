"""REST endpoints for user-uploaded PDF/DOCX ingestion, status polling, and 2-way deletion."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, ConfigDict

from backend.deps import get_document_ingestion_service
from backend.security import get_current_user_id
from backend.services.documents import (
    DEFAULT_MAX_BYTES,
    DocumentIngestionService,
    DocumentManifest,
    DocumentParseError,
    DocumentQuotaExceededError,
    DocumentTooLargeError,
    UnsupportedDocumentError,
    validate_doc_id,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

_READ_CHUNK_BYTES = 1024 * 1024  # 1 MB chunked upload read


class DocumentStatusResponse(BaseModel):
    """Public status payload returned for upload, list, and polling endpoints."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    status: str
    page_count: int | None = None
    section_count: int = 0
    chunk_count: int = 0
    used_toc_fallback: bool = False
    ocr_pages: list[int] = []
    warnings: list[str] = []
    error_message: str | None = None
    created_at: int
    expires_at: int

    @classmethod
    def from_manifest(cls, manifest: DocumentManifest) -> DocumentStatusResponse:
        return cls(
            doc_id=manifest.doc_id,
            filename=manifest.filename,
            file_type=manifest.file_type,
            size_bytes=manifest.size_bytes,
            status=manifest.status,
            page_count=manifest.page_count,
            section_count=manifest.section_count,
            chunk_count=manifest.chunk_count,
            used_toc_fallback=manifest.used_toc_fallback,
            ocr_pages=manifest.ocr_pages,
            warnings=manifest.warnings,
            error_message=manifest.error_message,
            created_at=manifest.created_at,
            expires_at=manifest.expires_at,
        )


class DocumentListResponse(BaseModel):
    """Response wrapper for GET /api/documents."""

    documents: list[DocumentStatusResponse]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Response wrapper for DELETE /api/documents/{doc_id}."""

    deleted: bool
    doc_id: str


async def _read_bounded_upload(upload: UploadFile, max_bytes: int = DEFAULT_MAX_BYTES) -> bytes:
    """Read an UploadFile incrementally and abort immediately once max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise DocumentTooLargeError(f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes.")
        chunks.append(chunk)
    return b"".join(chunks)


def _require_valid_doc_id(doc_id: str) -> str:
    try:
        return validate_doc_id(doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/upload", response_model=DocumentStatusResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Depends(get_current_user_id),
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentStatusResponse:
    """Accept a PDF/DOCX upload, validate magic bytes & quota, and enqueue progressive background indexing."""
    filename = file.filename or "document.bin"
    try:
        data = await _read_bounded_upload(file, max_bytes=DEFAULT_MAX_BYTES)
        manifest, should_process = service.accept_upload(user_id, data, filename)
    except DocumentTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except UnsupportedDocumentError as exc:
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)) from exc
    except DocumentQuotaExceededError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except DocumentParseError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        await file.close()

    if should_process:
        background_tasks.add_task(
            service.process_upload_background,
            user_id,
            manifest.doc_id,
            data,
            manifest.filename,
        )

    return DocumentStatusResponse.from_manifest(manifest)


@router.get("", response_model=DocumentListResponse)
def list_documents(
    user_id: str = Depends(get_current_user_id),
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentListResponse:
    """List all active (non-expired) documents belonging to the current user."""
    manifests = service.list_documents(user_id)
    items = [DocumentStatusResponse.from_manifest(m) for m in manifests]
    return DocumentListResponse(documents=items, total=len(items))


@router.get("/{doc_id}/status", response_model=DocumentStatusResponse)
def get_document_status(
    doc_id: str,
    user_id: str = Depends(get_current_user_id),
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentStatusResponse:
    """Poll progressive ingestion status for a document owned by the current user."""
    valid_id = _require_valid_doc_id(doc_id)
    manifest = service.get_status(user_id, valid_id)
    if manifest is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentStatusResponse.from_manifest(manifest)


@router.delete("/{doc_id}", response_model=DocumentDeleteResponse)
def delete_document(
    doc_id: str,
    user_id: str = Depends(get_current_user_id),
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentDeleteResponse:
    """Synchronously cancel background indexing and remove document artifacts from Qdrant and MinIO."""
    valid_id = _require_valid_doc_id(doc_id)
    deleted = service.delete_document(user_id, valid_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return DocumentDeleteResponse(deleted=True, doc_id=valid_id)
