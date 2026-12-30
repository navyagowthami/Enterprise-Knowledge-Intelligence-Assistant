"""Unit tests for SQLite metadata, query logging, and feedback storage."""

from src.models import DocumentRecord
from src.storage.metadata_db import MetadataDB


def test_document_crud_and_stats(tmp_path):
    db = MetadataDB(tmp_path / "test.db")
    doc = DocumentRecord(
        doc_id="doc_123",
        title="HR Policy",
        filename="hr.md",
        file_type="md",
        file_hash="abc123",
        department="Human Resources",
        tags=["hr", "leave"],
        page_count=2,
        chunk_count=6,
        char_count=3200,
        file_size_bytes=4096,
    )
    db.upsert_document(doc)

    fetched = db.get_document("doc_123")
    assert fetched is not None
    assert fetched.title == "HR Policy"
    assert fetched.tags == ["hr", "leave"]

    by_hash = db.get_document_by_hash("abc123")
    assert by_hash is not None and by_hash.doc_id == "doc_123"

    stats = db.get_stats()
    assert stats["doc_count"] == 1
    assert stats["chunk_count"] == 6

    log_id = db.log_query(
        query="How much PTO?",
        answer="20 days [1]",
        retrieval_mode="hybrid",
        provider="extractive",
        model="local",
        latency_ms=42.0,
        retrieval_ms=30.0,
        generation_ms=12.0,
        confidence=0.82,
        grounded=True,
        cited_docs=["hr.md"],
        department_filter="Human Resources",
    )
    db.record_feedback(log_id, 1, "Exact answer")
    logs = db.list_query_logs()
    assert len(logs) == 1
    assert logs[0]["feedback"] == 1
    assert logs[0]["cited_docs"] == ["hr.md"]

    assert db.delete_document("doc_123") is True
    assert db.get_document("doc_123") is None
