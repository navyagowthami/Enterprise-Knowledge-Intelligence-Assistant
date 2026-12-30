"""Shared domain models for documents, chunks, retrieval, Q&A, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class RawPage:
    """Extracted text segment from a source document (e.g., PDF page or full file)."""

    text: str
    page_number: int = 1
    section: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """Indexed text chunk with rich enterprise metadata."""

    chunk_id: str
    doc_id: str
    doc_title: str
    filename: str
    text: str
    chunk_index: int
    page_number: int = 1
    section: str = ""
    department: str = "General"
    tags: List[str] = field(default_factory=list)
    word_count: int = 0
    char_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "doc_title": self.doc_title,
            "filename": self.filename,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "section": self.section,
            "department": self.department,
            "tags": ",".join(self.tags),
            "word_count": self.word_count,
            "char_count": self.char_count,
        }


@dataclass
class DocumentRecord:
    """Metadata record persisted in SQLite for every ingested document."""

    doc_id: str
    title: str
    filename: str
    file_type: str
    file_hash: str
    department: str = "General"
    tags: List[str] = field(default_factory=list)
    page_count: int = 1
    chunk_count: int = 0
    char_count: int = 0
    file_size_bytes: int = 0
    uploaded_at: str = field(default_factory=utc_now_iso)
    status: str = "indexed"
    source_path: str = ""


@dataclass
class RetrievalResult:
    """A single chunk returned from hybrid, vector, or BM25 retrieval."""

    chunk_id: str
    doc_id: str
    doc_title: str
    filename: str
    text: str
    page_number: int = 1
    section: str = ""
    department: str = "General"
    tags: List[str] = field(default_factory=list)
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    vector_rank: Optional[int] = None
    bm25_rank: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Citation:
    """Inline citation referencing a retrieved enterprise source."""

    index: int
    doc_id: str
    doc_title: str
    filename: str
    page_number: int
    section: str
    department: str
    score: float
    snippet: str
    chunk_id: str


@dataclass
class QAResponse:
    """Structured answer returned by the RAG engine."""

    query: str
    answer: str
    citations: List[Citation]
    retrieved_chunks: List[RetrievalResult]
    provider: str
    model: str
    retrieval_mode: str
    latency_ms: float
    retrieval_ms: float
    generation_ms: float
    confidence: float
    grounded: bool
    warnings: List[str] = field(default_factory=list)
    query_log_id: Optional[int] = None


@dataclass
class IngestionSummary:
    """Outcome summary for an ingestion call."""

    doc_id: str
    filename: str
    title: str
    status: str  # "indexed" | "skipped_duplicate" | "failed"
    chunk_count: int = 0
    page_count: int = 0
    message: str = ""


@dataclass
class EvalQuestion:
    """Benchmark question for automated RAG evaluation."""

    eval_id: str
    question: str
    expected_doc: str
    expected_keywords: List[str]
    department: str = ""


@dataclass
class EvalResultItem:
    """Evaluation outcome for a single benchmark question."""

    eval_id: str
    question: str
    expected_doc: str
    retrieved_docs: List[str]
    hit_at_k: bool
    reciprocal_rank: float
    keyword_coverage: float
    confidence: float
    grounded: bool
    latency_ms: float
    answer_preview: str


@dataclass
class EvalReport:
    """Aggregate report from running the RAG evaluation suite."""

    run_at: str
    retrieval_mode: str
    top_k: int
    provider: str
    total_questions: int
    recall_at_k: float
    mrr: float
    avg_keyword_coverage: float
    grounding_rate: float
    avg_latency_ms: float
    items: List[EvalResultItem]
