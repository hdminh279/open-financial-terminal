"""Cross-Encoder Reranker using FlashRank ONNX CPU runtime.

Reranks candidate chunks retrieved from Dense, Sparse BM25, or Hybrid RRF
to elevate exact factual and regulatory answers to Rank 1.
"""

import logging
import os

from flashrank import Ranker, RerankRequest

from backend.ai.retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = "ms-marco-TinyBERT-L-2-v2"


class FlashRankReranker:
    """CPU-optimized Cross-Encoder Reranker powered by FlashRank."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
        max_length: int = 512,
    ) -> None:
        """Initialize FlashRank Ranker with an ONNX cross-encoder model."""
        resolved_model = model_name or os.getenv("RERANKER_MODEL") or DEFAULT_RERANKER_MODEL
        self.model_name = resolved_model
        logger.info("Initializing FlashRankReranker model '%s' on CPU...", resolved_model)
        kwargs = {"model_name": resolved_model, "max_length": max_length}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self.ranker = Ranker(**kwargs)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """Rerank a list of candidate RetrievedChunk objects.

        Args:
            query: The user query string.
            chunks: Candidate chunks retrieved from the vector/lexical search.
            top_k: Number of reranked chunks to return.

        Returns:
            List of reranked RetrievedChunk instances updated with new score and rank.
        """
        if not chunks:
            return []

        passages = [{"id": c.chunk_id, "text": c.text, "meta": c} for c in chunks]
        req = RerankRequest(query=query, passages=passages)
        results = self.ranker.rerank(req)

        reranked_chunks: list[RetrievedChunk] = []
        for rank_idx, item in enumerate(results[:top_k], start=1):
            original_chunk: RetrievedChunk = item["meta"]
            updated_chunk = original_chunk.model_copy(
                update={
                    "score": float(item["score"]),
                    "rank": rank_idx,
                    "retrieval_mode": f"{original_chunk.retrieval_mode}+rerank",
                }
            )
            reranked_chunks.append(updated_chunk)

        return reranked_chunks
