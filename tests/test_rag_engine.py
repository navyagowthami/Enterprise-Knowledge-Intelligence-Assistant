"""End-to-end tests for the grounded RAG engine and evaluation suite."""

from pathlib import Path

from src.config import AppConfig
from src.evaluation.metrics import run_evaluation
from src.generation.engine import RAGEngine
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import HybridRetriever
from src.storage.metadata_db import MetadataDB


def test_rag_engine_on_sample_docs_and_eval(tmp_path: Path):
    cfg = AppConfig(
        storage_dir=tmp_path / "storage",
        embedding_provider="tfidf",
        vector_store_backend="local",
        llm_provider="extractive",
        chunk_size=700,
        chunk_overlap=120,
    )
    db = MetadataDB(cfg.db_path)
    retriever = HybridRetriever(cfg)
    pipeline = IngestionPipeline(cfg, db, retriever)
    engine = RAGEngine(cfg, retriever, db)

    # Load built-in enterprise sample documents
    summaries = pipeline.load_sample_documents()
    assert len(summaries) == 4
    assert all(s.status == "indexed" for s in summaries)

    resp = engine.answer(
        "What is the response SLA for a SEV-1 outage?",
        retrieval_mode="hybrid",
        top_k=4,
    )
    assert "15" in resp.answer
    assert "[1]" in resp.answer
    assert resp.citations
    assert resp.citations[0].filename == "engineering_incident_playbook.md"
    assert resp.query_log_id is not None

    # Run automated evaluation suite
    report = run_evaluation(engine, retrieval_mode="hybrid", top_k=5, persist=True)
    assert report.total_questions == 10
    assert report.recall_at_k >= 0.8
    assert report.mrr >= 0.6
    assert len(db.list_eval_runs()) == 1
