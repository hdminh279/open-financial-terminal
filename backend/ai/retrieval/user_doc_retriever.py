"""Multi-tenant retriever with 1-batch neighbor expansion for user-uploaded documents.

Reuses shared Qdrant client, dense BGE embedding engine, sparse BM25 engine, and
FlashRank cross-encoder reranker via composition (zero duplicate model loading)
while enforcing strict tenant/TTL isolation on the ``user_uploaded_chunks`` collection.
"""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.http import models

from backend.ai.embeddings.base import EmbeddingStrategy
from backend.core.security import validate_user_id
from backend.services.documents.indexer import USER_UPLOADED_COLLECTION
from backend.services.documents.store import DocumentStatus, validate_doc_id

if TYPE_CHECKING:
    from backend.ai.retrieval.retriever import HybridRetriever

logger = logging.getLogger(__name__)

MAX_LIMIT = 20
MAX_CANDIDATE_LIMIT = 50
MAX_PREFETCH_LIMIT = 100
MAX_NEIGHBOR_WINDOW = 2
DEFAULT_MAX_MERGED_CHUNKS = 5
MAX_MERGED_CHUNKS_CAP = 10

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class UserDocRetrievalError(Exception):
    """Raised when Qdrant transport or query execution fails for a user document."""


class UserDocChunk(BaseModel):
    """Retrieved (and optionally neighbor-expanded) chunk from a user-uploaded document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    filename: str
    section_id: str
    section_title: str
    page_number: int | None = None
    page_end: int | None = None
    chunk_index: int = Field(ge=0)
    score: float
    rank: int = Field(ge=1)
    retrieval_mode: str
    text: str
    expanded_chunk_indices: list[int] = Field(default_factory=list)


class UserDocRetrievalResponse(BaseModel):
    """Container returned by UserDocRetriever with latency and retrieval mode metadata."""

    model_config = ConfigDict(frozen=True)

    query: str
    doc_id: str
    mode: str
    total_found: int
    latency_ms: float
    chunks: list[UserDocChunk] = Field(default_factory=list)


def build_user_doc_point_id(user_id: str, doc_id: str, chunk_index: int) -> str:
    """Compute the deterministic Qdrant UUIDv5 point ID matching the document chunker."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"user_doc:{user_id}:{doc_id}:{chunk_index}"))


def _sanitize_text(text: str) -> str:
    """Remove non-whitespace control characters while preserving Markdown line breaks and tabs."""
    return _CONTROL_CHARS_RE.sub("", text)


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


class UserDocRetriever:
    """Isolated retriever for user-uploaded PDF/DOCX chunks with contiguous neighbor expansion."""

    def __init__(
        self,
        *,
        qdrant_client: QdrantClient | None,
        dense_engine: EmbeddingStrategy | None,
        sparse_engine: Any | None,
        reranker: Any | None = None,
        reranker_provider: Callable[[], Any] | None = None,
        collection_name: str = USER_UPLOADED_COLLECTION,
    ) -> None:
        self._client = qdrant_client
        self._dense_engine = dense_engine
        self._sparse_engine = sparse_engine
        self._reranker = reranker
        self._reranker_provider = reranker_provider
        self._collection_name = collection_name

    @classmethod
    def from_hybrid_retriever(
        cls,
        hybrid_retriever: HybridRetriever,
        *,
        collection_name: str = USER_UPLOADED_COLLECTION,
    ) -> UserDocRetriever:
        """Create a UserDocRetriever sharing all loaded models from an existing HybridRetriever."""
        qdrant_client = hybrid_retriever.qdrant.client if hybrid_retriever.qdrant is not None else None
        return cls(
            qdrant_client=qdrant_client,
            dense_engine=hybrid_retriever.dense_engine,
            sparse_engine=hybrid_retriever.sparse_engine,
            reranker_provider=lambda: hybrid_retriever.reranker,
            collection_name=collection_name,
        )

    @property
    def collection_name(self) -> str:
        """Authoritative Qdrant collection name queried by this retriever."""
        return self._collection_name

    def _get_reranker(self) -> Any | None:
        if self._reranker is not None:
            return self._reranker
        if self._reranker_provider is not None:
            self._reranker = self._reranker_provider()
        return self._reranker

    def _build_mandatory_filter(
        self,
        user_id: str,
        doc_id: str,
        *,
        now_ts: int,
        section_id: str | None = None,
    ) -> models.Filter:
        """Build mandatory multi-tenant and TTL filter for every Qdrant search."""
        must: list[models.Condition] = [
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            models.FieldCondition(key="expires_at", range=models.Range(gt=now_ts)),
        ]
        if section_id:
            must.append(models.FieldCondition(key="section_id", match=models.MatchValue(value=section_id)))
        return models.Filter(must=must)

    def _encode_sparse_query(self, query: str) -> models.SparseVector:
        if self._sparse_engine is None:
            raise UserDocRetrievalError("Sparse BM25 engine is not available.")
        sparse_vec = list(self._sparse_engine.embed([query]))[0]
        indices = sparse_vec.indices.tolist() if hasattr(sparse_vec.indices, "tolist") else list(sparse_vec.indices)
        values = sparse_vec.values.tolist() if hasattr(sparse_vec.values, "tolist") else list(sparse_vec.values)
        return models.SparseVector(indices=indices, values=values)

    def _map_point_to_chunk(self, point: Any, *, rank: int, mode: str, score: float | None = None) -> UserDocChunk:
        payload = point.payload or {}
        raw_page = payload.get("page_number")
        page_number = int(raw_page) if raw_page is not None else None
        chunk_index = max(0, int(payload.get("chunk_index", 0)))
        resolved_score = float(score if score is not None else getattr(point, "score", 0.0) or 0.0)
        return UserDocChunk(
            chunk_id=str(point.id),
            doc_id=str(payload.get("doc_id", "")),
            filename=str(payload.get("filename", "")),
            section_id=str(payload.get("section_id", "")),
            section_title=str(payload.get("section_title", "")),
            page_number=page_number,
            page_end=page_number,
            chunk_index=chunk_index,
            score=resolved_score,
            rank=rank,
            retrieval_mode=mode,
            text=_sanitize_text(str(payload.get("text", ""))),
            expanded_chunk_indices=[chunk_index],
        )

    def _search_candidates(
        self,
        query: str,
        *,
        doc_status: DocumentStatus,
        qdrant_filter: models.Filter,
        candidate_limit: int,
        prefetch_limit: int,
    ) -> tuple[list[UserDocChunk], str]:
        assert self._client is not None
        sparse_vec = self._encode_sparse_query(query)

        if doc_status == "lexical_ready" or self._dense_engine is None:
            res = self._client.query_points(
                collection_name=self._collection_name,
                query=sparse_vec,
                using="bm25",
                query_filter=qdrant_filter,
                limit=candidate_limit,
            )
            mode = "bm25"
        else:
            dense_vec = self._dense_engine.embed_query(query)
            res = self._client.query_points(
                collection_name=self._collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_vec,
                        using="dense",
                        filter=qdrant_filter,
                        limit=prefetch_limit,
                    ),
                    models.Prefetch(
                        query=sparse_vec,
                        using="bm25",
                        filter=qdrant_filter,
                        limit=prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=candidate_limit,
            )
            mode = "hybrid_rrf"

        chunks = [self._map_point_to_chunk(pt, rank=idx, mode=mode) for idx, pt in enumerate(res.points, start=1)]
        return chunks, mode

    def _fetch_neighbors_batch(
        self,
        *,
        user_id: str,
        doc_id: str,
        missing_indices: set[int],
        now_ts: int,
        mode: str,
    ) -> dict[int, UserDocChunk]:
        """Fetch all missing neighbor chunks in one O(1) Qdrant retrieve() call with tenant checks."""
        if not missing_indices or self._client is None:
            return {}

        point_ids = [build_user_doc_point_id(user_id, doc_id, idx) for idx in sorted(missing_indices)]
        try:
            records = self._client.retrieve(
                collection_name=self._collection_name,
                ids=point_ids,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            logger.warning("Neighbor batch retrieve failed for doc=%s; returning unexpanded hits: %s", doc_id, exc)
            return {}

        neighbors: dict[int, UserDocChunk] = {}
        for record in records:
            payload = record.payload or {}
            # Defense-in-depth verification on direct point-ID lookups
            if payload.get("user_id") != user_id or payload.get("doc_id") != doc_id:
                continue
            expires_at = payload.get("expires_at")
            if expires_at is not None and int(expires_at) <= now_ts:
                continue
            chunk = self._map_point_to_chunk(record, rank=1, mode=mode, score=0.0)
            neighbors[chunk.chunk_index] = chunk
        return neighbors

    def _expand_and_merge_neighbors(
        self,
        hits: list[UserDocChunk],
        *,
        user_id: str,
        doc_id: str,
        neighbor_window: int,
        max_merged_chunks: int,
        respect_section_boundary: bool,
        now_ts: int,
        limit: int,
    ) -> list[UserDocChunk]:
        """Expand hits by +-neighbor_window and merge contiguous chunks without duplicating text."""
        if not hits or neighbor_window <= 0:
            return hits[:limit]

        hits_by_index: dict[int, UserDocChunk] = {}
        for hit in hits:
            existing = hits_by_index.get(hit.chunk_index)
            if existing is None or hit.score > existing.score:
                hits_by_index[hit.chunk_index] = hit

        requested_by_hit: dict[int, list[int]] = {}
        missing_indices: set[int] = set()
        for idx in hits_by_index:
            window_indices = [cand for cand in range(idx - neighbor_window, idx + neighbor_window + 1) if cand >= 0]
            requested_by_hit[idx] = window_indices
            for cand in window_indices:
                if cand not in hits_by_index:
                    missing_indices.add(cand)

        neighbor_map = self._fetch_neighbors_batch(
            user_id=user_id,
            doc_id=doc_id,
            missing_indices=missing_indices,
            now_ts=now_ts,
            mode=hits[0].retrieval_mode,
        )

        # Collect deduplicated allowed chunks respecting section boundaries
        allowed_chunks: dict[int, UserDocChunk] = {}
        for hit_idx, hit in hits_by_index.items():
            allowed_chunks[hit_idx] = hit
            for cand_idx in requested_by_hit[hit_idx]:
                if cand_idx == hit_idx or cand_idx in allowed_chunks:
                    continue
                cand = hits_by_index.get(cand_idx) or neighbor_map.get(cand_idx)
                if cand is None:
                    continue
                if respect_section_boundary and cand.section_id != hit.section_id:
                    continue
                allowed_chunks[cand_idx] = cand

        # Group contiguous chunk indices (breaking on gaps or section changes)
        ordered_indices = sorted(allowed_chunks)
        contiguous_runs: list[list[UserDocChunk]] = []
        current_run: list[UserDocChunk] = []

        for idx in ordered_indices:
            chunk = allowed_chunks[idx]
            if not current_run:
                current_run.append(chunk)
                continue
            prev = current_run[-1]
            same_run = chunk.chunk_index == prev.chunk_index + 1 and (
                not respect_section_boundary or chunk.section_id == prev.section_id
            )
            if same_run:
                current_run.append(chunk)
            else:
                contiguous_runs.append(current_run)
                current_run = [chunk]

        if current_run:
            contiguous_runs.append(current_run)

        # Split oversized runs evenly so every emitted block stays within max_merged_chunks
        bounded_groups: list[tuple[list[UserDocChunk], float]] = []
        for run in contiguous_runs:
            run_hit_scores = [hits_by_index[c.chunk_index].score for c in run if c.chunk_index in hits_by_index]
            run_fallback_score = max(run_hit_scores) if run_hit_scores else 0.0
            if len(run) <= max_merged_chunks:
                bounded_groups.append((run, run_fallback_score))
                continue
            parts = math.ceil(len(run) / max_merged_chunks)
            base_size, remainder = divmod(len(run), parts)
            offset = 0
            for part_idx in range(parts):
                size = base_size + (1 if part_idx < remainder else 0)
                sub_run = run[offset : offset + size]
                offset += size
                sub_hits = [hits_by_index[c.chunk_index].score for c in sub_run if c.chunk_index in hits_by_index]
                sub_score = max(sub_hits) if sub_hits else run_fallback_score
                bounded_groups.append((sub_run, sub_score))

        merged_blocks: list[UserDocChunk] = []
        for group, group_score in bounded_groups:
            group_hits = [hits_by_index[c.chunk_index] for c in group if c.chunk_index in hits_by_index]
            primary = max(group_hits, key=lambda c: c.score) if group_hits else group[0]
            pages = [c.page_number for c in group if c.page_number is not None]
            merged_text = "\n\n".join(c.text for c in group if c.text.strip())
            merged_blocks.append(
                UserDocChunk(
                    chunk_id=primary.chunk_id,
                    doc_id=primary.doc_id,
                    filename=primary.filename,
                    section_id=primary.section_id,
                    section_title=primary.section_title,
                    page_number=min(pages) if pages else None,
                    page_end=max(pages) if pages else None,
                    chunk_index=primary.chunk_index,
                    score=group_score,
                    rank=1,
                    retrieval_mode=primary.retrieval_mode,
                    text=merged_text,
                    expanded_chunk_indices=[c.chunk_index for c in group],
                )
            )

        merged_blocks.sort(key=lambda c: (-c.score, c.chunk_index))
        return [block.model_copy(update={"rank": rank}) for rank, block in enumerate(merged_blocks[:limit], start=1)]

    def retrieve(
        self,
        query: str,
        *,
        user_id: str,
        doc_id: str,
        doc_status: DocumentStatus = "ready",
        section_id: str | None = None,
        limit: int = 5,
        candidate_limit: int = 20,
        prefetch_limit: int = 40,
        neighbor_window: int = 1,
        max_merged_chunks: int = DEFAULT_MAX_MERGED_CHUNKS,
        respect_section_boundary: bool = True,
        now_ts: int | None = None,
    ) -> UserDocRetrievalResponse:
        """Retrieve relevant chunks for an owned document with progressive mode and neighbor expansion."""
        t0 = time.perf_counter()
        uid = validate_user_id(user_id)
        did = validate_doc_id(doc_id)
        clean_query = (query or "").strip()

        safe_limit = _clamp(limit, 1, MAX_LIMIT)
        safe_candidates = _clamp(max(candidate_limit, safe_limit), safe_limit, MAX_CANDIDATE_LIMIT)
        safe_prefetch = _clamp(max(prefetch_limit, safe_candidates), safe_candidates, MAX_PREFETCH_LIMIT)
        safe_window = _clamp(neighbor_window, 0, MAX_NEIGHBOR_WINDOW)
        safe_max_merged = _clamp(max_merged_chunks, 1, MAX_MERGED_CHUNKS_CAP)
        current_ts = int(time.time()) if now_ts is None else now_ts

        def _empty(mode: str) -> UserDocRetrievalResponse:
            return UserDocRetrievalResponse(
                query=clean_query,
                doc_id=did,
                mode=mode,
                total_found=0,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                chunks=[],
            )

        if not clean_query:
            return _empty("empty_query")
        if doc_status == "processing":
            return _empty("not_ready")
        if doc_status == "failed":
            return _empty("failed")
        if self._client is None:
            raise UserDocRetrievalError("Qdrant client is not available.")

        try:
            if not self._client.collection_exists(self._collection_name):
                return _empty("not_found")
            qdrant_filter = self._build_mandatory_filter(uid, did, now_ts=current_ts, section_id=section_id)
            candidates, base_mode = self._search_candidates(
                clean_query,
                doc_status=doc_status,
                qdrant_filter=qdrant_filter,
                candidate_limit=safe_candidates,
                prefetch_limit=safe_prefetch,
            )
        except UserDocRetrievalError:
            raise
        except Exception as exc:
            logger.error("User document retrieval failed for doc=%s: %s", did, exc)
            raise UserDocRetrievalError(f"Qdrant retrieval failed for document '{did}': {exc}") from exc

        if not candidates:
            return _empty(base_mode)

        reranker = self._get_reranker()
        if reranker is not None:
            hits = reranker.rerank(query=clean_query, chunks=candidates, top_k=safe_limit)
            final_mode = f"{base_mode}+rerank"
        else:
            hits = candidates[:safe_limit]
            final_mode = base_mode

        expanded = self._expand_and_merge_neighbors(
            hits,
            user_id=uid,
            doc_id=did,
            neighbor_window=safe_window,
            max_merged_chunks=safe_max_merged,
            respect_section_boundary=respect_section_boundary,
            now_ts=current_ts,
            limit=safe_limit,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return UserDocRetrievalResponse(
            query=clean_query,
            doc_id=did,
            mode=final_mode,
            total_found=len(expanded),
            latency_ms=latency_ms,
            chunks=expanded,
        )
