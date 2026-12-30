"""Reciprocal Rank Fusion (RRF) and lightweight contextual reranking."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from src.models import RetrievalResult
from src.retrieval.bm25_index import tokenize


def _parse_tags(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    return [t.strip() for t in str(raw or "").split(",") if t.strip()]


def reciprocal_rank_fusion(
    vector_hits: List[Tuple[Dict[str, Any], str, float]],
    bm25_hits: List[Tuple[Dict[str, Any], str, float]],
    *,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.4,
    rrf_k: int = 60,
) -> List[RetrievalResult]:
    """Fuse vector and BM25 ranked lists using weighted Reciprocal Rank Fusion."""
    by_id: Dict[str, RetrievalResult] = {}

    # Normalize max possible RRF contribution to [0, 1] scale
    total_w = max(vector_weight + bm25_weight, 1e-6)
    vw = vector_weight / total_w
    bw = bm25_weight / total_w
    max_possible_rrf = (vw + bw) / (rrf_k + 1)

    for rank, (meta, text, v_score) in enumerate(vector_hits, start=1):
        cid = str(meta.get("chunk_id", ""))
        item = by_id.get(cid)
        if item is None:
            item = RetrievalResult(
                chunk_id=cid,
                doc_id=str(meta.get("doc_id", "")),
                doc_title=str(meta.get("doc_title", "")),
                filename=str(meta.get("filename", "")),
                text=text,
                page_number=int(meta.get("page_number", 1)),
                section=str(meta.get("section", "")),
                department=str(meta.get("department", "General")),
                tags=_parse_tags(meta.get("tags")),
            )
            by_id[cid] = item
        item.vector_score = float(v_score)
        item.vector_rank = rank
        item.rrf_score += vw / (rrf_k + rank)

    for rank, (meta, text, b_score) in enumerate(bm25_hits, start=1):
        cid = str(meta.get("chunk_id", ""))
        item = by_id.get(cid)
        if item is None:
            item = RetrievalResult(
                chunk_id=cid,
                doc_id=str(meta.get("doc_id", "")),
                doc_title=str(meta.get("doc_title", "")),
                filename=str(meta.get("filename", "")),
                text=text,
                page_number=int(meta.get("page_number", 1)),
                section=str(meta.get("section", "")),
                department=str(meta.get("department", "General")),
                tags=_parse_tags(meta.get("tags")),
            )
            by_id[cid] = item
        item.bm25_score = float(b_score)
        item.bm25_rank = rank
        item.rrf_score += bw / (rrf_k + rank)

    results = list(by_id.values())
    for r in results:
        r.rrf_score = min(1.0, r.rrf_score / max_possible_rrf) if max_possible_rrf > 0 else 0.0
        r.score = r.rrf_score
    results.sort(key=lambda x: x.score, reverse=True)
    return results


def rerank_results(
    query: str,
    candidates: List[RetrievalResult],
    top_k: Optional[int] = None,
) -> List[RetrievalResult]:
    """Contextual reranker combining RRF fusion, term coverage, phrase & header match."""
    if not candidates:
        return []

    q_lower = query.lower().strip()
    q_tokens = tokenize(query)
    q_set = set(q_tokens)

    # Extract 2-word phrases for exact phrase bonus
    q_bigrams = [
        f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)
    ]

    for r in candidates:
        body_lower = r.text.lower()
        header_lower = f"{r.doc_title} {r.section}".lower()
        body_tokens = set(tokenize(r.text))
        header_tokens = set(tokenize(header_lower))

        term_coverage = len(q_set & body_tokens) / max(1, len(q_set)) if q_set else 0.0
        header_cov = len(q_set & header_tokens) / max(1, len(q_set)) if q_set else 0.0

        phrase_bonus = 0.0
        if len(q_lower) >= 6 and q_lower in body_lower:
            phrase_bonus = 1.0
        elif q_bigrams:
            matches = sum(1 for bg in q_bigrams if re.search(r"\b" + re.escape(bg) + r"\b", body_lower))
            phrase_bonus = matches / len(q_bigrams)

        dual_signal = 1.0 if (r.vector_rank is not None and r.bm25_rank is not None) else 0.0

        # Weighted blend keeping final score cleanly in [0, 1]
        blended = (
            0.50 * r.rrf_score
            + 0.25 * term_coverage
            + 0.12 * phrase_bonus
            + 0.08 * header_cov
            + 0.05 * dual_signal
        )
        r.rerank_score = min(1.0, max(0.0, blended))
        r.score = r.rerank_score

    candidates.sort(key=lambda x: x.score, reverse=True)
    return candidates[:top_k] if top_k is not None else candidates
