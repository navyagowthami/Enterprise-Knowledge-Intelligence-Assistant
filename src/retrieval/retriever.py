"""Unified Hybrid Retriever combining Vector Search, BM25, RRF, and Reranking."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.config import AppConfig
from src.models import Chunk, RetrievalResult
from src.retrieval.bm25_index import BM25Index
from src.retrieval.embeddings import BaseEmbedder, create_embedder
from src.retrieval.reranker import reciprocal_rank_fusion, rerank_results
from src.retrieval.vector_store import BaseVectorStore, create_vector_store

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Orchestrates embedding, vector storage, BM25 lexical index, and hybrid retrieval."""

    def __init__(
        self,
        config: AppConfig,
        embedder: Optional[BaseEmbedder] = None,
        vector_store: Optional[BaseVectorStore] = None,
        bm25_index: Optional[BM25Index] = None,
    ) -> None:
        self.config = config
        self.embedder = embedder or create_embedder(config)
        self.vector_store = vector_store or create_vector_store(config)
        self.bm25 = bm25_index or BM25Index(config.bm25_path)

    @property
    def status_info(self) -> Dict[str, Any]:
        return {
            "embedding_provider": self.embedder.provider_name,
            "embedding_model": self.embedder.model_name,
            "vector_backend": self.vector_store.backend_name,
            "vector_count": self.vector_store.count(),
            "bm25_count": self.bm25.count(),
        }

    def index_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        if self.embedder.is_stateful:
            # Corpus-fitted embedders (TF-IDF) refit over all chunks so vectors share one space
            existing = self.vector_store.get_all_chunks()
            existing_map = {c.chunk_id: c for c in existing}
            for c in chunks:
                existing_map[c.chunk_id] = c
            all_chunks = sorted(existing_map.values(), key=lambda x: (x.doc_id, x.chunk_index))
            all_texts = [f"{c.doc_title}\n{c.section}\n{c.text}" for c in all_chunks]
            self.embedder.fit_corpus(all_texts)
            all_vecs = self.embedder.embed_documents(all_texts)
            self.vector_store.clear()
            self.vector_store.upsert(all_chunks, all_vecs)
        else:
            texts = [f"{c.doc_title}\n{c.section}\n{c.text}" for c in chunks]
            vecs = self.embedder.embed_documents(texts)
            self.vector_store.upsert(chunks, vecs)

        self.bm25.add_chunks(chunks)

    def delete_document(self, doc_id: str) -> None:
        self.vector_store.delete_by_doc_id(doc_id)
        self.bm25.delete_by_doc_id(doc_id)

    def clear(self) -> None:
        self.vector_store.clear()
        self.bm25.clear()

    def get_document_chunks(self, doc_id: str) -> List[Chunk]:
        return self.vector_store.get_all_chunks(doc_id=doc_id)

    def get_all_tags(self) -> List[str]:
        tags = set()
        for chunk in self.vector_store.get_all_chunks():
            tags.update(chunk.tags)
        return sorted(tags)

    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
        department: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
        use_reranker: bool = True,
        vector_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
    ) -> List[RetrievalResult]:
        k = top_k or self.config.top_k
        mode = mode.lower().strip()
        vw = self.config.vector_weight if vector_weight is None else vector_weight
        bw = self.config.bm25_weight if bm25_weight is None else bm25_weight
        fetch_k = max(k * 3, 12)

        if not query.strip() or (self.vector_store.count() == 0 and self.bm25.count() == 0):
            return []

        vector_hits = []
        bm25_hits = []

        if mode in ("hybrid", "vector"):
            try:
                q_vec = self.embedder.embed_query(query)
                if q_vec.size > 1:
                    vector_hits = self.vector_store.search(
                        q_vec,
                        top_k=fetch_k,
                        department=department,
                        doc_ids=doc_ids,
                        tag=tag,
                    )
            except Exception as exc:
                logger.warning("Vector search failed: %s", exc)

        if mode in ("hybrid", "bm25"):
            bm25_hits = self.bm25.search(
                query,
                top_k=fetch_k,
                department=department,
                doc_ids=doc_ids,
                tag=tag,
            )

        if mode == "vector":
            results = reciprocal_rank_fusion(vector_hits, [], vector_weight=1.0, bm25_weight=0.0, rrf_k=self.config.rrf_k)
            for r in results:
                r.score = r.vector_score
            results.sort(key=lambda x: x.score, reverse=True)
            return results[:k]

        if mode == "bm25":
            results = reciprocal_rank_fusion([], bm25_hits, vector_weight=0.0, bm25_weight=1.0, rrf_k=self.config.rrf_k)
            for r in results:
                r.score = r.bm25_score
            results.sort(key=lambda x: x.score, reverse=True)
            return results[:k]

        # Hybrid RRF fusion + optional contextual reranking
        fused = reciprocal_rank_fusion(
            vector_hits,
            bm25_hits,
            vector_weight=vw,
            bm25_weight=bw,
            rrf_k=self.config.rrf_k,
        )
        if use_reranker:
            return rerank_results(query, fused, top_k=k)
        return fused[:k]
