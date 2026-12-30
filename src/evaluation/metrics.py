"""Automated RAG evaluation suite (Recall@K, MRR, Keyword Coverage, Grounding)."""

from __future__ import annotations

from typing import List, Optional

from src.evaluation.dataset import SAMPLE_EVAL_QUESTIONS
from src.generation.engine import RAGEngine
from src.models import EvalQuestion, EvalReport, EvalResultItem, utc_now_iso


def run_evaluation(
    engine: RAGEngine,
    *,
    questions: Optional[List[EvalQuestion]] = None,
    retrieval_mode: str = "hybrid",
    top_k: int = 5,
    provider_override: Optional[str] = None,
    persist: bool = True,
) -> EvalReport:
    """Execute golden QA evaluation suite and optionally persist results to SQLite."""
    dataset = questions or SAMPLE_EVAL_QUESTIONS
    items: List[EvalResultItem] = []

    hits = 0
    rr_sum = 0.0
    kw_sum = 0.0
    grounded_count = 0
    latency_sum = 0.0
    used_provider = provider_override or engine.config.llm_provider

    for q in dataset:
        resp = engine.answer(
            q.question,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            use_reranker=True,
            provider_override=provider_override,
            log_query=False,
        )
        used_provider = resp.provider
        retrieved_docs = [c.filename for c in resp.retrieved_chunks]

        # Rank of first matching expected document
        rr = 0.0
        hit = False
        for rank, fname in enumerate(retrieved_docs, start=1):
            if fname.lower() == q.expected_doc.lower():
                hit = True
                rr = 1.0 / rank
                break

        if hit:
            hits += 1
        rr_sum += rr

        combined_text = (resp.answer + " " + " ".join(c.text for c in resp.retrieved_chunks[:3])).lower()
        if q.expected_keywords:
            matched = sum(1 for kw in q.expected_keywords if kw.lower() in combined_text)
            kw_cov = matched / len(q.expected_keywords)
        else:
            kw_cov = 1.0
        kw_sum += kw_cov

        if resp.grounded:
            grounded_count += 1
        latency_sum += resp.latency_ms

        preview = resp.answer.replace("\n", " ").strip()
        if len(preview) > 180:
            preview = preview[:177] + "..."

        items.append(
            EvalResultItem(
                eval_id=q.eval_id,
                question=q.question,
                expected_doc=q.expected_doc,
                retrieved_docs=retrieved_docs,
                hit_at_k=hit,
                reciprocal_rank=rr,
                keyword_coverage=kw_cov,
                confidence=resp.confidence,
                grounded=resp.grounded,
                latency_ms=resp.latency_ms,
                answer_preview=preview,
            )
        )

    n = max(1, len(dataset))
    report = EvalReport(
        run_at=utc_now_iso(),
        retrieval_mode=retrieval_mode,
        top_k=top_k,
        provider=used_provider,
        total_questions=len(dataset),
        recall_at_k=hits / n,
        mrr=rr_sum / n,
        avg_keyword_coverage=kw_sum / n,
        grounding_rate=grounded_count / n,
        avg_latency_ms=latency_sum / n,
        items=items,
    )

    if persist:
        engine.db.save_eval_run(report)

    return report
