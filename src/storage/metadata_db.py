"""SQLite persistence for documents, query logs, user feedback, and evaluation runs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.models import DocumentRecord, EvalReport, utc_now_iso


class MetadataDB:
    """Thread-safe lightweight SQLite store for enterprise RAG metadata & analytics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    department TEXT NOT NULL DEFAULT 'General',
                    tags TEXT NOT NULL DEFAULT '[]',
                    page_count INTEGER NOT NULL DEFAULT 1,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    uploaded_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    source_path TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
                CREATE INDEX IF NOT EXISTS idx_documents_dept ON documents(department);

                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    department_filter TEXT DEFAULT '',
                    retrieval_mode TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    retrieval_ms REAL NOT NULL,
                    generation_ms REAL NOT NULL,
                    confidence REAL NOT NULL,
                    grounded INTEGER NOT NULL,
                    num_sources INTEGER NOT NULL,
                    cited_docs TEXT NOT NULL DEFAULT '[]',
                    feedback INTEGER DEFAULT NULL,
                    feedback_comment TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_query_logs_created ON query_logs(created_at);

                CREATE TABLE IF NOT EXISTS eval_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_at TEXT NOT NULL,
                    retrieval_mode TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    total_questions INTEGER NOT NULL,
                    recall_at_k REAL NOT NULL,
                    mrr REAL NOT NULL,
                    avg_keyword_coverage REAL NOT NULL,
                    grounding_rate REAL NOT NULL,
                    avg_latency_ms REAL NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------
    def upsert_document(self, doc: DocumentRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, filename, file_type, file_hash, department,
                    tags, page_count, chunk_count, char_count, file_size_bytes,
                    uploaded_at, status, source_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title=excluded.title,
                    filename=excluded.filename,
                    file_type=excluded.file_type,
                    file_hash=excluded.file_hash,
                    department=excluded.department,
                    tags=excluded.tags,
                    page_count=excluded.page_count,
                    chunk_count=excluded.chunk_count,
                    char_count=excluded.char_count,
                    file_size_bytes=excluded.file_size_bytes,
                    uploaded_at=excluded.uploaded_at,
                    status=excluded.status,
                    source_path=excluded.source_path
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.filename,
                    doc.file_type,
                    doc.file_hash,
                    doc.department,
                    json.dumps(doc.tags),
                    doc.page_count,
                    doc.chunk_count,
                    doc.char_count,
                    doc.file_size_bytes,
                    doc.uploaded_at,
                    doc.status,
                    doc.source_path,
                ),
            )

    def _row_to_doc(self, row: sqlite3.Row) -> DocumentRecord:
        try:
            tags = json.loads(row["tags"]) if row["tags"] else []
        except json.JSONDecodeError:
            tags = []
        return DocumentRecord(
            doc_id=row["doc_id"],
            title=row["title"],
            filename=row["filename"],
            file_type=row["file_type"],
            file_hash=row["file_hash"],
            department=row["department"],
            tags=tags,
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            char_count=row["char_count"],
            file_size_bytes=row["file_size_bytes"],
            uploaded_at=row["uploaded_at"],
            status=row["status"],
            source_path=row["source_path"],
        )

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? LIMIT 1", (file_hash,)
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_document(self, doc_id: str) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def list_documents(self, department: Optional[str] = None) -> List[DocumentRecord]:
        with self._connect() as conn:
            if department and department != "All":
                rows = conn.execute(
                    "SELECT * FROM documents WHERE department = ? ORDER BY uploaded_at DESC",
                    (department,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
            return [self._row_to_doc(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def get_departments(self) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT department FROM documents ORDER BY department"
            ).fetchall()
            return [r["department"] for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            doc_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS doc_count,
                    COALESCE(SUM(chunk_count), 0) AS chunk_count,
                    COALESCE(SUM(page_count), 0) AS page_count,
                    COALESCE(SUM(char_count), 0) AS char_count,
                    COUNT(DISTINCT department) AS dept_count
                FROM documents
                """
            ).fetchone()

            q_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS query_count,
                    COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms,
                    COALESCE(AVG(confidence), 0.0) AS avg_confidence,
                    COALESCE(SUM(CASE WHEN grounded = 1 THEN 1 ELSE 0 END), 0) AS grounded_count,
                    COALESCE(SUM(CASE WHEN feedback = 1 THEN 1 ELSE 0 END), 0) AS thumbs_up,
                    COALESCE(SUM(CASE WHEN feedback = -1 THEN 1 ELSE 0 END), 0) AS thumbs_down
                FROM query_logs
                """
            ).fetchone()

            q_count = int(q_row["query_count"] or 0)
            return {
                "doc_count": int(doc_row["doc_count"] or 0),
                "chunk_count": int(doc_row["chunk_count"] or 0),
                "page_count": int(doc_row["page_count"] or 0),
                "char_count": int(doc_row["char_count"] or 0),
                "dept_count": int(doc_row["dept_count"] or 0),
                "query_count": q_count,
                "avg_latency_ms": float(q_row["avg_latency_ms"] or 0.0),
                "avg_confidence": float(q_row["avg_confidence"] or 0.0),
                "grounding_rate": (
                    float(q_row["grounded_count"] or 0) / q_count if q_count else 0.0
                ),
                "thumbs_up": int(q_row["thumbs_up"] or 0),
                "thumbs_down": int(q_row["thumbs_down"] or 0),
            }

    # ------------------------------------------------------------------
    # Query Logs & Feedback
    # ------------------------------------------------------------------
    def log_query(
        self,
        *,
        query: str,
        answer: str,
        retrieval_mode: str,
        provider: str,
        model: str,
        latency_ms: float,
        retrieval_ms: float,
        generation_ms: float,
        confidence: float,
        grounded: bool,
        cited_docs: List[str],
        department_filter: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO query_logs (
                    created_at, query, answer, department_filter, retrieval_mode,
                    provider, model, latency_ms, retrieval_ms, generation_ms,
                    confidence, grounded, num_sources, cited_docs
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    query,
                    answer,
                    department_filter,
                    retrieval_mode,
                    provider,
                    model,
                    latency_ms,
                    retrieval_ms,
                    generation_ms,
                    confidence,
                    1 if grounded else 0,
                    len(cited_docs),
                    json.dumps(cited_docs),
                ),
            )
            return int(cur.lastrowid)

    def record_feedback(self, query_log_id: int, rating: int, comment: str = "") -> None:
        """Record thumbs up (1) or thumbs down (-1) feedback."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE query_logs SET feedback = ?, feedback_comment = ? WHERE id = ?",
                (1 if rating > 0 else -1, comment, query_log_id),
            )

    def list_query_logs(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM query_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["cited_docs"] = json.loads(d["cited_docs"]) if d["cited_docs"] else []
                except json.JSONDecodeError:
                    d["cited_docs"] = []
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # Evaluation Runs
    # ------------------------------------------------------------------
    def save_eval_run(self, report: EvalReport) -> int:
        details = [
            {
                "eval_id": item.eval_id,
                "question": item.question,
                "expected_doc": item.expected_doc,
                "retrieved_docs": item.retrieved_docs,
                "hit_at_k": item.hit_at_k,
                "reciprocal_rank": item.reciprocal_rank,
                "keyword_coverage": item.keyword_coverage,
                "confidence": item.confidence,
                "grounded": item.grounded,
                "latency_ms": item.latency_ms,
                "answer_preview": item.answer_preview,
            }
            for item in report.items
        ]
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO eval_runs (
                    run_at, retrieval_mode, top_k, provider, total_questions,
                    recall_at_k, mrr, avg_keyword_coverage, grounding_rate,
                    avg_latency_ms, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.run_at,
                    report.retrieval_mode,
                    report.top_k,
                    report.provider,
                    report.total_questions,
                    report.recall_at_k,
                    report.mrr,
                    report.avg_keyword_coverage,
                    report.grounding_rate,
                    report.avg_latency_ms,
                    json.dumps(details),
                ),
            )
            return int(cur.lastrowid)

    def list_eval_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM eval_runs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                try:
                    d["details"] = json.loads(d["details_json"]) if d["details_json"] else []
                except json.JSONDecodeError:
                    d["details"] = []
                out.append(d)
            return out

    def reset_all(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM documents;
                DELETE FROM query_logs;
                DELETE FROM eval_runs;
                """
            )
