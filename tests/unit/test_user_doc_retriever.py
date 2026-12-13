"""Offline unit tests for UserDocRetriever, progressive mode, neighbor expansion, and tenant isolation."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from qdrant_client import QdrantClient

from backend.ai.embeddings.base import EmbeddingStrategy
from backend.ai.retrieval.user_doc_retriever import (
    MAX_LIMIT,
    UserDocChunk,
    UserDocRetrievalError,
    UserDocRetriever,
    build_user_doc_point_id,
)
from backend.services.documents.chunker import DocumentChunk
from backend.services.documents.indexer import USER_UPLOADED_COLLECTION, UserDocumentIndexer


@dataclass
class _FakeSparseVec:
    indices: list[int]
    values: list[float]


class _LexicalSparseEngine:
    """Deterministic bag-of-words sparse encoder so in-memory Qdrant BM25 ranks real keyword matches."""

    def embed(self, texts: list[str]) -> list[_FakeSparseVec]:
        vectors: list[_FakeSparseVec] = []
        for text in texts:
            counts: dict[int, float] = {}
            for raw_token in text.lower().split():
                token = "".join(ch for ch in raw_token if ch.isalnum())
                if not token:
                    continue
                bucket = (sum(ord(c) * (idx + 1) for idx, c in enumerate(token)) % 1000) + 1
                counts[bucket] = counts.get(bucket, 0.0) + 1.0
            if not counts:
                counts[1] = 1.0
            sorted_items = sorted(counts.items())
            vectors.append(
                _FakeSparseVec(
                    indices=[k for k, _ in sorted_items],
                    values=[v for _, v in sorted_items],
                )
            )
        return vectors


class _SpyDenseEngine(EmbeddingStrategy):
    """Deterministic 4-dim dense embedder that tracks embed_query calls."""

    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.query_calls = 0

    @property
    def dimension(self) -> int:
        return self._dim

    @property
    def model_name(self) -> str:
        return "spy-bge-test"

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return [0.5, 0.5, 0.5, 0.5]


class _ScoreByChunkIndexReranker:
    """Deterministic stub reranker that scores chunks using a predefined chunk_index -> score map."""

    def __init__(self, scores_by_index: dict[int, float]) -> None:
        self._scores = scores_by_index
        self.calls = 0

    def rerank(self, query: str, chunks: list[UserDocChunk], top_k: int = 10) -> list[UserDocChunk]:
        self.calls += 1
        ranked = sorted(chunks, key=lambda c: self._scores.get(c.chunk_index, 0.01), reverse=True)[:top_k]
        return [
            chunk.model_copy(
                update={
                    "score": float(self._scores.get(chunk.chunk_index, 0.01)),
                    "rank": rank_idx,
                    "retrieval_mode": f"{chunk.retrieval_mode}+rerank",
                }
            )
            for rank_idx, chunk in enumerate(ranked, start=1)
        ]


def _make_chunks(
    *,
    user_id: str,
    doc_id: str,
    expires_at: int,
    entries: list[tuple[str, str, int | None, str]],
    filename: str = "annual_report.pdf",
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for idx, (sec_id, sec_title, page_num, text) in enumerate(entries):
        chunks.append(
            DocumentChunk(
                point_id=build_user_doc_point_id(user_id, doc_id, idx),
                doc_id=doc_id,
                user_id=user_id,
                filename=filename,
                section_id=sec_id,
                section_title=sec_title,
                page_number=page_num,
                chunk_index=idx,
                token_count=max(1, len(text.split())),
                text=text,
                expires_at=expires_at,
            )
        )
    return chunks


def _seed_qdrant(
    chunks: list[DocumentChunk],
    *,
    include_dense: bool = True,
) -> tuple[QdrantClient, _SpyDenseEngine, _LexicalSparseEngine]:
    client = QdrantClient(":memory:")
    dense = _SpyDenseEngine(dim=4)
    sparse = _LexicalSparseEngine()
    indexer = UserDocumentIndexer(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        dense_dim=4,
    )
    indexer.index_lexical(chunks)
    if include_dense:
        indexer.index_dense(chunks, batch_size=8)
    return client, dense, sparse


def test_lexical_ready_uses_bm25_and_skips_dense_embed_query() -> None:
    uid = str(uuid.uuid4())
    did = str(uuid.uuid4())
    now_ts = int(time.time())
    chunks = _make_chunks(
        user_id=uid,
        doc_id=did,
        expires_at=now_ts + 3600,
        entries=[
            ("note_18", "Note 18 Debt", 147, "Table Header: Long-Term Debt (in millions of VND)"),
            ("note_18", "Note 18 Debt", 147, "Senior Bond VICB2426001 matures in 2027 at 9.5% coupon."),
            ("note_18", "Note 18 Debt", 148, "Total Long-Term Debt: 12,500 million VND. Secured by land."),
        ],
    )
    client, dense, sparse = _seed_qdrant(chunks, include_dense=False)
    reranker = _ScoreByChunkIndexReranker({1: 0.95})
    retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=reranker,
    )

    resp = retriever.retrieve(
        "VICB2426001 2027 coupon",
        user_id=uid,
        doc_id=did,
        doc_status="lexical_ready",
        limit=1,
        neighbor_window=1,
        now_ts=now_ts,
    )

    assert dense.query_calls == 0
    assert resp.mode == "bm25+rerank"
    assert resp.total_found == 1
    block = resp.chunks[0]
    assert block.expanded_chunk_indices == [0, 1, 2]
    assert block.page_number == 147
    assert block.page_end == 148
    assert "Table Header" in block.text
    assert "VICB2426001" in block.text
    assert "Total Long-Term Debt" in block.text


def test_ready_uses_hybrid_rrf_and_invokes_dense_embed_query() -> None:
    uid = str(uuid.uuid4())
    did = str(uuid.uuid4())
    now_ts = int(time.time())
    chunks = _make_chunks(
        user_id=uid,
        doc_id=did,
        expires_at=now_ts + 3600,
        entries=[
            ("sec_1", "Overview", 1, "Consolidated revenue grew 18 percent year over year."),
            ("sec_1", "Overview", 2, "Operating cash flow reached record levels in fiscal 2024."),
        ],
    )
    client, dense, sparse = _seed_qdrant(chunks, include_dense=True)
    reranker = _ScoreByChunkIndexReranker({0: 0.91})
    retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=reranker,
    )

    resp = retriever.retrieve(
        "consolidated revenue growth",
        user_id=uid,
        doc_id=did,
        doc_status="ready",
        limit=1,
        neighbor_window=1,
        now_ts=now_ts,
    )

    assert dense.query_calls == 1
    assert resp.mode == "hybrid_rrf+rerank"
    assert resp.total_found == 1
    assert resp.chunks[0].expanded_chunk_indices == [0, 1]
    assert resp.chunks[0].page_number == 1
    assert resp.chunks[0].page_end == 2


def test_neighbor_expansion_respects_section_boundary_and_fallback_override() -> None:
    uid = str(uuid.uuid4())
    did = str(uuid.uuid4())
    now_ts = int(time.time())
    chunks = _make_chunks(
        user_id=uid,
        doc_id=did,
        expires_at=now_ts + 3600,
        entries=[
            ("sec_0", "Board of Directors", 10, "End of governance chapter unrelated to debt."),
            ("sec_1", "Note 18 Debt", 11, "Target debt covenant detail for 2027 bond maturity."),
            ("sec_1", "Note 18 Debt", 11, "Debt footnote and collateral summary."),
            ("sec_2", "Note 19 Leases", 12, "Start of leases chapter unrelated to debt."),
        ],
    )
    client, dense, sparse = _seed_qdrant(chunks, include_dense=True)
    reranker = _ScoreByChunkIndexReranker({1: 0.94})
    retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=reranker,
    )

    # Default: strict section boundary drops sec_0 neighbor (chunk 0)
    strict_resp = retriever.retrieve(
        "debt covenant 2027",
        user_id=uid,
        doc_id=did,
        limit=1,
        neighbor_window=1,
        respect_section_boundary=True,
        now_ts=now_ts,
    )
    assert strict_resp.chunks[0].expanded_chunk_indices == [1, 2]
    assert "governance chapter" not in strict_resp.chunks[0].text

    # TOC-fallback mode: allow_cross_section permits expanding across synthetic page-group boundary
    relaxed_resp = retriever.retrieve(
        "debt covenant 2027",
        user_id=uid,
        doc_id=did,
        limit=1,
        neighbor_window=1,
        respect_section_boundary=False,
        now_ts=now_ts,
    )
    assert relaxed_resp.chunks[0].expanded_chunk_indices == [0, 1, 2]


def test_overlapping_adjacent_hits_merge_without_duplication_and_respect_cap() -> None:
    uid = str(uuid.uuid4())
    did = str(uuid.uuid4())
    now_ts = int(time.time())
    entries = [
        ("sec_a", "Financial Tables", 20 + i // 2, f"UNIQUE_BLOCK_{i} revenue debt covenant row {i}") for i in range(7)
    ]
    chunks = _make_chunks(user_id=uid, doc_id=did, expires_at=now_ts + 3600, entries=entries)
    client, dense, sparse = _seed_qdrant(chunks, include_dense=True)

    # Hits at 2 and 3 overlap: windows [1,2,3] and [2,3,4] -> merged once into [1,2,3,4]
    reranker = _ScoreByChunkIndexReranker({2: 0.96, 3: 0.84})
    retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=reranker,
    )

    resp = retriever.retrieve(
        "revenue debt covenant",
        user_id=uid,
        doc_id=did,
        limit=2,
        neighbor_window=1,
        max_merged_chunks=5,
        now_ts=now_ts,
    )
    assert resp.total_found == 1
    assert resp.chunks[0].expanded_chunk_indices == [1, 2, 3, 4]
    assert resp.chunks[0].score == pytest.approx(0.96)
    assert resp.chunks[0].text.count("UNIQUE_BLOCK_2") == 1
    assert resp.chunks[0].text.count("UNIQUE_BLOCK_3") == 1

    # Cap enforcement: hits at 1, 2, 3, 4, 5 expand to [0..6] (7 chunks) -> split cleanly into <= 3 per block
    wide_reranker = _ScoreByChunkIndexReranker({1: 0.9, 2: 0.88, 3: 0.85, 4: 0.82, 5: 0.8})
    capped_retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=wide_reranker,
    )
    capped_resp = capped_retriever.retrieve(
        "revenue debt covenant",
        user_id=uid,
        doc_id=did,
        limit=5,
        neighbor_window=1,
        max_merged_chunks=3,
        now_ts=now_ts,
    )
    all_emitted = [idx for block in capped_resp.chunks for idx in block.expanded_chunk_indices]
    assert len(all_emitted) == len(set(all_emitted))
    assert all(len(block.expanded_chunk_indices) <= 3 for block in capped_resp.chunks)


def test_multi_tenant_isolation_and_ttl_expiry() -> None:
    user_a = str(uuid.uuid4())
    user_b = str(uuid.uuid4())
    doc_a = str(uuid.uuid4())
    now_ts = int(time.time())
    chunks = _make_chunks(
        user_id=user_a,
        doc_id=doc_a,
        expires_at=now_ts + 60,
        entries=[("sec_1", "Secret", 1, "Confidential acquisition target alpha valuation 500M.")],
    )
    client, dense, sparse = _seed_qdrant(chunks, include_dense=True)
    retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=None,
    )

    # Cross-tenant IDOR attempt by User B must yield 0 results
    idor_resp = retriever.retrieve(
        "Confidential acquisition alpha",
        user_id=user_b,
        doc_id=doc_a,
        now_ts=now_ts,
    )
    assert idor_resp.total_found == 0
    assert idor_resp.chunks == []

    # Expired TTL must yield 0 results even for the rightful owner
    expired_resp = retriever.retrieve(
        "Confidential acquisition alpha",
        user_id=user_a,
        doc_id=doc_a,
        now_ts=now_ts + 120,
    )
    assert expired_resp.total_found == 0

    # Invalid UUID inputs are rejected immediately
    with pytest.raises(ValueError, match="user_id"):
        retriever.retrieve("test", user_id="../evil", doc_id=doc_a)
    with pytest.raises(ValueError, match="doc_id"):
        retriever.retrieve("test", user_id=user_a, doc_id="not-a-uuid")


def test_status_gates_missing_collection_and_qdrant_errors() -> None:
    uid = str(uuid.uuid4())
    did = str(uuid.uuid4())
    client = QdrantClient(":memory:")
    dense = _SpyDenseEngine(dim=4)
    sparse = _LexicalSparseEngine()
    retriever = UserDocRetriever(
        qdrant_client=client,
        dense_engine=dense,
        sparse_engine=sparse,
        reranker=None,
    )

    assert retriever.retrieve("any query", user_id=uid, doc_id=did, doc_status="processing").mode == "not_ready"
    assert retriever.retrieve("any query", user_id=uid, doc_id=did, doc_status="failed").mode == "failed"
    assert retriever.retrieve("   ", user_id=uid, doc_id=did, doc_status="ready").mode == "empty_query"
    assert retriever.retrieve("any query", user_id=uid, doc_id=did, doc_status="ready").mode == "not_found"

    broken_client = MagicMock()
    broken_client.collection_exists.side_effect = RuntimeError("connection refused")
    broken_retriever = UserDocRetriever(
        qdrant_client=broken_client,
        dense_engine=dense,
        sparse_engine=sparse,
    )
    with pytest.raises(UserDocRetrievalError, match="connection refused"):
        broken_retriever.retrieve("any query", user_id=uid, doc_id=did)


def test_neighbor_batch_failure_and_defense_in_depth_and_sanitization() -> None:
    uid = str(uuid.uuid4())
    other_uid = str(uuid.uuid4())
    did = str(uuid.uuid4())
    now_ts = int(time.time())

    hit_point = SimpleNamespace(
        id=build_user_doc_point_id(uid, did, 1),
        score=0.88,
        payload={
            "user_id": uid,
            "doc_id": did,
            "filename": "report.pdf",
            "section_id": "sec_1",
            "section_title": "Summary",
            "page_number": 5,
            "chunk_index": 1,
            "text": "Clean\x00 text\x07\nSecond line",
            "expires_at": now_ts + 300,
        },
    )
    tampered_neighbor = SimpleNamespace(
        id=build_user_doc_point_id(uid, did, 0),
        payload={
            "user_id": other_uid,
            "doc_id": did,
            "filename": "other.pdf",
            "section_id": "sec_1",
            "section_title": "Other",
            "page_number": 4,
            "chunk_index": 0,
            "text": "LEAKED OTHER TENANT TEXT",
            "expires_at": now_ts + 300,
        },
    )

    mock_client = MagicMock()
    mock_client.collection_exists.return_value = True
    mock_client.query_points.return_value = SimpleNamespace(points=[hit_point])
    mock_client.retrieve.return_value = [tampered_neighbor]

    retriever = UserDocRetriever(
        qdrant_client=mock_client,
        dense_engine=_SpyDenseEngine(),
        sparse_engine=_LexicalSparseEngine(),
        reranker=None,
    )
    resp = retriever.retrieve("clean text", user_id=uid, doc_id=did, limit=500, neighbor_window=50, now_ts=now_ts)
    assert resp.total_found == 1
    assert resp.chunks[0].text == "Clean text\nSecond line"
    assert "LEAKED" not in resp.chunks[0].text
    # Neighbor fetch happens in one single batch call, clamped to MAX_NEIGHBOR_WINDOW (<= 2)
    assert mock_client.retrieve.call_count == 1
    assert len(mock_client.retrieve.call_args.kwargs["ids"]) <= 3
    assert mock_client.query_points.call_args.kwargs["limit"] <= 50
    assert MAX_LIMIT == 20

    # Neighbor retrieve transport failure degrades gracefully to unexpanded hit
    mock_client.retrieve.side_effect = RuntimeError("timeout")
    degraded = retriever.retrieve("clean text", user_id=uid, doc_id=did, now_ts=now_ts)
    assert degraded.total_found == 1
    assert degraded.chunks[0].expanded_chunk_indices == [1]


def test_from_hybrid_retriever_shares_models_without_eager_reranker_load() -> None:
    reranker_accessed = False

    class _FakeHybrid:
        def __init__(self) -> None:
            self.qdrant = SimpleNamespace(client=MagicMock())
            self.dense_engine = _SpyDenseEngine()
            self.sparse_engine = _LexicalSparseEngine()

        @property
        def reranker(self) -> object:
            nonlocal reranker_accessed
            reranker_accessed = True
            return _ScoreByChunkIndexReranker({})

    hybrid = _FakeHybrid()
    user_retriever = UserDocRetriever.from_hybrid_retriever(hybrid)  # type: ignore[arg-type]

    assert user_retriever.collection_name == USER_UPLOADED_COLLECTION
    assert reranker_accessed is False
    assert user_retriever._get_reranker() is not None
    assert reranker_accessed is True
