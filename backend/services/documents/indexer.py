"""Progressive Qdrant indexer (BM25 lexical -> batched Dense BGE) for user-uploaded documents."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

from backend.ai.embeddings.base import EmbeddingStrategy
from backend.ai.embeddings.factory import EmbeddingFactory
from backend.ai.vectordb.qdrant_client import QdrantStorage
from backend.core.security import validate_user_id
from backend.services.documents.chunker import DocumentChunk
from backend.services.documents.store import validate_doc_id

logger = logging.getLogger(__name__)

USER_UPLOADED_COLLECTION = "user_uploaded_chunks"
DEFAULT_DENSE_DIM = 384
DEFAULT_DENSE_BATCH_SIZE = 32


class UserDocumentIndexer:
    """Manages isolated Qdrant indexing and deletion for user-uploaded document chunks."""

    def __init__(
        self,
        qdrant_storage: QdrantStorage | None = None,
        *,
        qdrant_client: QdrantClient | None = None,
        dense_engine: EmbeddingStrategy | None = None,
        sparse_engine: Any | None = None,
        collection_name: str = USER_UPLOADED_COLLECTION,
        dense_dim: int = DEFAULT_DENSE_DIM,
    ) -> None:
        self._client = qdrant_client or (qdrant_storage.client if qdrant_storage is not None else None)
        self._dense_engine = dense_engine
        self._sparse_engine = sparse_engine
        self._collection_name = collection_name
        self._dense_dim = dense_dim
        self._lock = threading.Lock()
        self._collection_ready = False

    @property
    def collection_name(self) -> str:
        """Authoritative Qdrant collection name for isolated user document chunks."""
        return self._collection_name

    @property
    def is_available(self) -> bool:
        """Return True when a Qdrant client instance is configured."""
        return self._client is not None

    def _get_sparse_engine(self) -> Any:
        if self._sparse_engine is None:
            with self._lock:
                if self._sparse_engine is None:
                    from fastembed import SparseTextEmbedding

                    logger.info("Lazy-loading FastEmbed sparse BM25 model for user document indexing.")
                    self._sparse_engine = SparseTextEmbedding(model_name="Qdrant/bm25")
        return self._sparse_engine

    def _get_dense_engine(self) -> EmbeddingStrategy:
        if self._dense_engine is None:
            with self._lock:
                if self._dense_engine is None:
                    self._dense_engine = EmbeddingFactory.create()
        return self._dense_engine

    def ensure_collection(self) -> bool:
        """Idempotently create the isolated user_uploaded_chunks collection and 6 payload indexes."""
        if self._client is None:
            return False
        if self._collection_ready:
            return True

        with self._lock:
            if self._collection_ready:
                return True
            if not self._client.collection_exists(self._collection_name):
                self._client.create_collection(
                    collection_name=self._collection_name,
                    vectors_config={
                        "dense": models.VectorParams(
                            size=self._dense_dim,
                            distance=models.Distance.COSINE,
                            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
                        )
                    },
                    sparse_vectors_config={
                        "bm25": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
                    },
                )
                self._setup_payload_indexes()
            self._collection_ready = True
            return True

    def _setup_payload_indexes(self) -> None:
        """Create the 6 payload indexes required for tenant filtering, citations, and TTL cleanup."""
        assert self._client is not None
        for field in ("user_id", "doc_id", "section_id"):
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        for field in ("page_number", "chunk_index", "expires_at"):
            self._client.create_payload_index(
                collection_name=self._collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.INTEGER,
            )

    def index_lexical(
        self,
        chunks: list[DocumentChunk],
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Phase 1 (<1s): Compute BM25 sparse vectors and upsert points with full payloads."""
        if not chunks or self._client is None:
            return True
        if cancel_event is not None and cancel_event.is_set():
            return False

        self.ensure_collection()
        texts = [c.text for c in chunks]
        sparse_vecs = list(self._get_sparse_engine().embed(texts))

        if cancel_event is not None and cancel_event.is_set():
            return False

        points: list[models.PointStruct] = []
        for chunk, svec in zip(chunks, sparse_vecs, strict=True):
            indices = svec.indices.tolist() if hasattr(svec.indices, "tolist") else list(svec.indices)
            values = svec.values.tolist() if hasattr(svec.values, "tolist") else list(svec.values)
            points.append(
                models.PointStruct(
                    id=chunk.point_id,
                    vector={"bm25": models.SparseVector(indices=indices, values=values)},
                    payload={
                        "user_id": chunk.user_id,
                        "doc_id": chunk.doc_id,
                        "filename": chunk.filename,
                        "section_id": chunk.section_id,
                        "section_title": chunk.section_title,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "token_count": chunk.token_count,
                        "text": chunk.text,
                        "expires_at": chunk.expires_at,
                    },
                )
            )

        self._client.upsert(collection_name=self._collection_name, points=points, wait=True)
        return True

    def index_dense(
        self,
        chunks: list[DocumentChunk],
        *,
        batch_size: int = DEFAULT_DENSE_BATCH_SIZE,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Phase 2 (background): Embed dense vectors in batches and attach via update_vectors."""
        if not chunks or self._client is None:
            return True

        self.ensure_collection()
        dense_engine = self._get_dense_engine()
        step = max(1, batch_size)

        for start in range(0, len(chunks), step):
            if cancel_event is not None and cancel_event.is_set():
                return False

            batch = chunks[start : start + step]
            vectors = dense_engine.embed_documents([c.text for c in batch], batch_size=step)

            if cancel_event is not None and cancel_event.is_set():
                return False

            point_vectors = [
                models.PointVectors(id=chunk.point_id, vector={"dense": vec})
                for chunk, vec in zip(batch, vectors, strict=True)
            ]
            self._client.update_vectors(
                collection_name=self._collection_name,
                points=point_vectors,
                wait=True,
            )

        return True

    def delete_document(self, user_id: str, doc_id: str) -> None:
        """Delete all Qdrant points matching both user_id and doc_id."""
        if self._client is None:
            return
        uid = validate_user_id(user_id)
        did = validate_doc_id(doc_id)
        if not self._client.collection_exists(self._collection_name):
            return
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(key="user_id", match=models.MatchValue(value=uid)),
                        models.FieldCondition(key="doc_id", match=models.MatchValue(value=did)),
                    ]
                )
            ),
            wait=True,
        )

    def delete_expired(self, *, now_ts: int | None = None) -> None:
        """Delete all Qdrant points whose expires_at timestamp is at or before now_ts."""
        if self._client is None:
            return
        if not self._client.collection_exists(self._collection_name):
            return
        cutoff = int(time.time()) if now_ts is None else now_ts
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="expires_at", range=models.Range(lte=cutoff))])
            ),
            wait=True,
        )
