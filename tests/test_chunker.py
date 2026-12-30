"""Unit tests for structure-aware chunking."""

from src.ingestion.chunker import chunk_pages
from src.models import RawPage


def test_chunk_pages_preserves_sections_and_metadata():
    text = (
        "# Security Policy\n\n"
        "Passwords must be at least 14 characters long.\n\n"
        "## Incident Reporting\n\n"
        "Report lost laptops within 2 hours to IT Security."
    )
    pages = [RawPage(text=text, page_number=1)]
    chunks = chunk_pages(
        pages,
        doc_id="doc_test",
        doc_title="Security Policy",
        filename="sec.md",
        department="IT & Security",
        tags=["security", "sop"],
        chunk_size=300,
        chunk_overlap=40,
    )
    assert len(chunks) >= 2
    sections = [c.section for c in chunks]
    assert "Security Policy" in sections
    assert "Incident Reporting" in sections
    assert all(c.department == "IT & Security" for c in chunks)
    assert all(c.tags == ["security", "sop"] for c in chunks)


def test_chunk_pages_splits_long_text_with_bounds():
    long_para = " ".join(f"EnterprisePolicyTerm{i}" for i in range(250))
    pages = [RawPage(text=long_para, page_number=2)]
    chunks = chunk_pages(
        pages,
        doc_id="doc_long",
        doc_title="Long Doc",
        filename="long.txt",
        chunk_size=400,
        chunk_overlap=60,
    )
    assert len(chunks) > 3
    assert all(c.page_number == 2 for c in chunks)
    assert all(c.char_count <= 520 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
