"""Integration tests for hybrid retrieval (TF-IDF + Local NumPy + BM25 + RRF)."""

from pathlib import Path

from src.config import AppConfig
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import HybridRetriever
from src.storage.metadata_db import MetadataDB


def _build_test_stack(tmp_path: Path):
    cfg = AppConfig(
        storage_dir=tmp_path / "storage",
        embedding_provider="tfidf",
        vector_store_backend="local",
        llm_provider="extractive",
        chunk_size=600,
        chunk_overlap=100,
    )
    db = MetadataDB(cfg.db_path)
    retriever = HybridRetriever(cfg)
    pipeline = IngestionPipeline(cfg, db, retriever)
    return cfg, db, retriever, pipeline


def test_hybrid_retrieval_and_filters(tmp_path):
    _, db, retriever, pipeline = _build_test_stack(tmp_path)

    res1 = pipeline.ingest_bytes(
        "hr.md",
        b"# HR Leave Policy\n\nFull-time employees get 20 days of annual PTO and 5 days carryover.",
        department="Human Resources",
        tags=["pto", "policy"],
    )
    res2 = pipeline.ingest_bytes(
        "sec.md",
        b"# IT Security SOP\n\nCorporate SSO requires 14 character passwords and FIDO2 MFA.",
        department="IT & Security",
        tags=["mfa", "security"],
    )
    # Duplicate detection check
    dup = pipeline.ingest_bytes(
        "hr_copy.md",
        b"# HR Leave Policy\n\nFull-time employees get 20 days of annual PTO and 5 days carryover.",
        department="Human Resources",
    )
    assert res1.status == "indexed"
    assert res2.status == "indexed"
    assert dup.status == "skipped_duplicate"

    hits = retriever.retrieve("SEV-1 SSO password length MFA", mode="hybrid", top_k=3)
    assert hits
    assert hits[0].filename == "sec.md"

    # Department filter should restrict results
    hr_only = retriever.retrieve(
        "password MFA policy",
        mode="hybrid",
        department="Human Resources",
        top_k=3,
    )
    assert all(r.department == "Human Resources" for r in hr_only)

    # Deletion cleans up both vector and BM25 stores
    assert pipeline.delete_document(res2.doc_id) is True
    assert db.get_stats()["doc_count"] == 1
    assert retriever.vector_store.count() == 1
    assert retriever.bm25.count() == 1
