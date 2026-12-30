"""Grounded RAG Q&A engine with citations, confidence estimation, and logging."""

from __future__ import annotations

import logging
import re
import time
from typing import Dict, List, Optional

from src.config import AppConfig
from src.generation.providers import ExtractiveLocalProvider, create_llm_provider
from src.models import Citation, QAResponse, RetrievalResult
from src.retrieval.bm25_index import tokenize
from src.retrieval.retriever import HybridRetriever
from src.storage.metadata_db import MetadataDB

logger = logging.getLogger(__name__)


def _build_citations(chunks: List[RetrievalResult]) -> List[Citation]:
    citations: List[Citation] = []
    for idx, ch in enumerate(chunks, start=1):
        snippet = ch.text.strip().replace("\n", " ")
        if len(snippet) > 360:
            snippet = snippet[:357].rsplit(" ", 1)[0] + "..."
        citations.append(
            Citation(
                index=idx,
                doc_id=ch.doc_id,
                doc_title=ch.doc_title,
                filename=ch.filename,
                page_number=ch.page_number,
                section=ch.section or "General",
                department=ch.department,
                score=ch.score,
                snippet=snippet,
                chunk_id=ch.chunk_id,
            )
        )
    return citations


def _estimate_grounding(answer: str, chunks: List[RetrievalResult]) -> float:
    """Estimate fraction of answer content tokens grounded in retrieved sources."""
    if not answer or not chunks:
        return 0.0
    ans_tokens = set(tokenize(answer))
    if not ans_tokens:
        return 0.0
    source_text = " ".join(c.text for c in chunks)
    src_tokens = set(tokenize(source_text))
    return len(ans_tokens & src_tokens) / max(1, len(ans_tokens))


def _extract_cited_doc_names(answer: str, citations: List[Citation]) -> List[str]:
    indices = {int(m) for m in re.findall(r"\[(\d+)\]", answer)}
    docs: List[str] = []
    for c in citations:
        if c.index in indices and c.filename not in docs:
            docs.append(c.filename)
    if not docs and citations:
        docs = [c.filename for c in citations[:2]]
    return docs


class RAGEngine:
    """Coordinates retrieval, grounded synthesis, citation building, and telemetry."""

    def __init__(
        self,
        config: AppConfig,
        retriever: HybridRetriever,
        db: MetadataDB,
    ) -> None:
        self.config = config
        self.retriever = retriever
        self.db = db

    def answer(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        retrieval_mode: str = "hybrid",
        department: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
        use_reranker: bool = True,
        provider_override: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
        log_query: bool = True,
    ) -> QAResponse:
        t0 = time.perf_counter()
        warnings: List[str] = []

        # 1. Retrieve relevant passages
        t_ret0 = time.perf_counter()
        chunks = self.retriever.retrieve(
            query,
            top_k=top_k or self.config.top_k,
            mode=retrieval_mode,
            department=department,
            doc_ids=doc_ids,
            tag=tag,
            use_reranker=use_reranker,
        )
        retrieval_ms = (time.perf_counter() - t_ret0) * 1000.0

        citations = _build_citations(chunks)

        # 2. Check evidence sufficiency
        if not chunks:
            answer_text = (
                "I could not find any relevant documents in the indexed knowledge base. "
                "Try uploading documents in the **Knowledge Base** page or broadening your filters."
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            log_id = None
            if log_query:
                log_id = self.db.log_query(
                    query=query,
                    answer=answer_text,
                    retrieval_mode=retrieval_mode,
                    provider="none",
                    model="none",
                    latency_ms=total_ms,
                    retrieval_ms=retrieval_ms,
                    generation_ms=0.0,
                    confidence=0.0,
                    grounded=False,
                    cited_docs=[],
                    department_filter=department or "",
                )
            return QAResponse(
                query=query,
                answer=answer_text,
                citations=[],
                retrieved_chunks=[],
                provider="none",
                model="none",
                retrieval_mode=retrieval_mode,
                latency_ms=total_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                confidence=0.0,
                grounded=False,
                warnings=["No matching passages found."],
                query_log_id=log_id,
            )

        max_score = max(c.score for c in chunks)
        low_evidence = max_score < self.config.min_relevance_score
        if low_evidence:
            warnings.append(
                f"Low retrieval confidence ({max_score:.2f} < {self.config.min_relevance_score:.2f}). "
                "Verify the answer against source passages."
            )

        # 3. Generate grounded answer with safe fallback
        t_gen0 = time.perf_counter()
        try:
            provider = create_llm_provider(self.config, override_provider=provider_override)
            answer_text = provider.generate(query, chunks, chat_history=chat_history)
            if not answer_text:
                raise RuntimeError("LLM returned an empty response.")
            used_provider = provider.provider_name
            used_model = provider.model_name
        except Exception as exc:
            logger.warning("Primary LLM provider failed (%s); falling back to local extractive mode.", exc)
            warnings.append(
                f"LLM provider unavailable ({exc}). Used local extractive synthesis instead."
            )
            fallback = ExtractiveLocalProvider()
            answer_text = fallback.generate(query, chunks, chat_history=chat_history)
            used_provider = fallback.provider_name
            used_model = fallback.model_name
        generation_ms = (time.perf_counter() - t_gen0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Confidence & grounding check
        grounding_overlap = _estimate_grounding(answer_text, chunks)
        avg_top_score = sum(c.score for c in chunks[:3]) / max(1, len(chunks[:3]))
        confidence = min(1.0, max(0.0, 0.55 * max_score + 0.25 * avg_top_score + 0.20 * grounding_overlap))
        has_refusal = "could not find sufficient information" in answer_text.lower()
        grounded = (not low_evidence) and (not has_refusal) and (grounding_overlap >= 0.45)

        cited_docs = _extract_cited_doc_names(answer_text, citations)

        log_id = None
        if log_query:
            log_id = self.db.log_query(
                query=query,
                answer=answer_text,
                retrieval_mode=retrieval_mode,
                provider=used_provider,
                model=used_model,
                latency_ms=total_ms,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                confidence=confidence,
                grounded=grounded,
                cited_docs=cited_docs,
                department_filter=department or "",
            )

        return QAResponse(
            query=query,
            answer=answer_text,
            citations=citations,
            retrieved_chunks=chunks,
            provider=used_provider,
            model=used_model,
            retrieval_mode=retrieval_mode,
            latency_ms=total_ms,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            confidence=confidence,
            grounded=grounded,
            warnings=warnings,
            query_log_id=log_id,
        )
