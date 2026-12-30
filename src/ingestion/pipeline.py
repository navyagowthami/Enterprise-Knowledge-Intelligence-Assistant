"""End-to-end document ingestion pipeline with SHA-256 deduplication."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List, Optional

from src.config import AppConfig
from src.ingestion.chunker import chunk_pages
from src.ingestion.loaders import load_document_bytes, load_document_path, SUPPORTED_EXTENSIONS
from src.models import Chunk, DocumentRecord, IngestionSummary, utc_now_iso
from src.retrieval.retriever import HybridRetriever
from src.storage.metadata_db import MetadataDB


def _compute_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("_")
    return cleaned or "document.txt"


def _make_doc_id(file_hash: str) -> str:
    return f"doc_{file_hash[:12]}"


class IngestionPipeline:
    """Handles parsing, deduplicating, chunking, persisting, and indexing documents."""

    def __init__(
        self,
        config: AppConfig,
        db: MetadataDB,
        retriever: HybridRetriever,
    ) -> None:
        self.config = config
        self.db = db
        self.retriever = retriever

    def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        *,
        department: str = "General",
        tags: Optional[List[str]] = None,
        custom_title: Optional[str] = None,
        overwrite: bool = False,
    ) -> IngestionSummary:
        """Ingest an uploaded file's bytes into SQLite, Vector Store, and BM25 index."""
        file_hash = _compute_hash(data)
        existing = self.db.get_document_by_hash(file_hash)
        if existing and not overwrite:
            return IngestionSummary(
                doc_id=existing.doc_id,
                filename=filename,
                title=existing.title,
                status="skipped_duplicate",
                chunk_count=existing.chunk_count,
                page_count=existing.page_count,
                message=f"Already indexed as '{existing.title}' ({existing.filename}).",
            )

        try:
            pages, file_type, inferred_title = load_document_bytes(filename, data)
        except Exception as exc:
            return IngestionSummary(
                doc_id="",
                filename=filename,
                title=filename,
                status="failed",
                message=str(exc),
            )

        doc_id = _make_doc_id(file_hash)
        title = (custom_title or inferred_title).strip() or filename
        clean_tags = [t.strip() for t in (tags or []) if t.strip()]

        # If overwriting, clear previous index entries first
        if existing and overwrite:
            self.retriever.delete_document(existing.doc_id)

        chunks = chunk_pages(
            pages,
            doc_id=doc_id,
            doc_title=title,
            filename=filename,
            department=department,
            tags=clean_tags,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

        # Persist source file so users can reindex after changing chunk settings
        saved_path = self.config.uploads_dir / f"{doc_id}_{_safe_filename(filename)}"
        saved_path.write_bytes(data)

        # Index chunks into Vector Store & BM25
        self.retriever.index_chunks(chunks)

        total_chars = sum(len(p.text) for p in pages)
        record = DocumentRecord(
            doc_id=doc_id,
            title=title,
            filename=filename,
            file_type=file_type,
            file_hash=file_hash,
            department=department,
            tags=clean_tags,
            page_count=len(pages),
            chunk_count=len(chunks),
            char_count=total_chars,
            file_size_bytes=len(data),
            uploaded_at=utc_now_iso(),
            status="indexed",
            source_path=str(saved_path),
        )
        self.db.upsert_document(record)

        return IngestionSummary(
            doc_id=doc_id,
            filename=filename,
            title=title,
            status="indexed",
            chunk_count=len(chunks),
            page_count=len(pages),
            message=f"Indexed {len(chunks)} chunks across {len(pages)} page(s).",
        )

    def ingest_path(
        self,
        path: Path,
        *,
        department: str = "General",
        tags: Optional[List[str]] = None,
        custom_title: Optional[str] = None,
        overwrite: bool = False,
    ) -> IngestionSummary:
        data = path.read_bytes()
        return self.ingest_bytes(
            path.name,
            data,
            department=department,
            tags=tags,
            custom_title=custom_title,
            overwrite=overwrite,
        )

    def load_sample_documents(self, overwrite: bool = False) -> List[IngestionSummary]:
        """Load built-in realistic enterprise sample documents."""
        sample_meta = {
            "hr_leave_and_benefits_policy.md": ("Human Resources", ["hr", "policy", "benefits", "leave"]),
            "it_security_and_access_sop.md": ("IT & Security", ["security", "mfa", "vpn", "soc2", "sop"]),
            "engineering_incident_playbook.md": ("Engineering", ["incident", "oncall", "sla", "playbook"]),
            "q4_2025_product_roadmap.txt": ("Product", ["roadmap", "q4", "strategy", "okrs"]),
        }
        summaries: List[IngestionSummary] = []
        if not self.config.sample_docs_dir.exists():
            return summaries

        for path in sorted(self.config.sample_docs_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                dept, tags = sample_meta.get(path.name, ("General", ["sample"]))
                summaries.append(
                    self.ingest_path(
                        path,
                        department=dept,
                        tags=tags,
                        overwrite=overwrite,
                    )
                )
        return summaries

    def delete_document(self, doc_id: str) -> bool:
        doc = self.db.get_document(doc_id)
        if not doc:
            return False
        self.retriever.delete_document(doc_id)
        if doc.source_path:
            p = Path(doc.source_path)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        return self.db.delete_document(doc_id)

    def reindex_all(self) -> List[IngestionSummary]:
        """Re-chunk and re-index all stored documents using current config parameters."""
        docs = self.db.list_documents()
        self.retriever.clear()
        summaries: List[IngestionSummary] = []

        for doc in docs:
            src_path = Path(doc.source_path) if doc.source_path else None
            if not src_path or not src_path.exists():
                summaries.append(
                    IngestionSummary(
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        title=doc.title,
                        status="failed",
                        message="Original source file missing on disk.",
                    )
                )
                continue
            data = src_path.read_bytes()
            pages, _, _ = load_document_bytes(doc.filename, data)
            chunks = chunk_pages(
                pages,
                doc_id=doc.doc_id,
                doc_title=doc.title,
                filename=doc.filename,
                department=doc.department,
                tags=doc.tags,
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap,
            )
            self.retriever.index_chunks(chunks)
            doc.chunk_count = len(chunks)
            doc.page_count = len(pages)
            doc.uploaded_at = utc_now_iso()
            self.db.upsert_document(doc)
            summaries.append(
                IngestionSummary(
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    title=doc.title,
                    status="indexed",
                    chunk_count=len(chunks),
                    page_count=len(pages),
                    message=f"Re-indexed {len(chunks)} chunks.",
                )
            )
        return summaries

    def get_document_chunks(self, doc_id: str) -> List[Chunk]:
        return self.retriever.get_document_chunks(doc_id)
