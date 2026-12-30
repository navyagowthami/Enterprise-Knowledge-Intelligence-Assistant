"""Persistent vector store with ChromaDB primary backend and NumPy fallback."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import AppConfig
from src.models import Chunk

logger = logging.getLogger(__name__)


def _matches_filters(
    meta: Dict[str, Any],
    *,
    department: Optional[str] = None,
    doc_ids: Optional[List[str]] = None,
    tag: Optional[str] = None,
) -> bool:
    if department and department != "All" and meta.get("department") != department:
        return False
    if doc_ids and meta.get("doc_id") not in doc_ids:
        return False
    if tag and tag != "All":
        tags_raw = str(meta.get("tags", ""))
        tags_list = [t.strip().lower() for t in tags_raw.split(",") if t.strip()]
        if tag.lower() not in tags_list:
            return False
    return True


class BaseVectorStore(ABC):
    backend_name: str = "base"

    @abstractmethod
    def upsert(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        """Insert or update chunk records and their L2-normalized embeddings."""

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        *,
        department: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], str, float]]:
        """Return list of (metadata, text, cosine_similarity)."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""

    @abstractmethod
    def get_all_chunks(self, doc_id: Optional[str] = None) -> List[Chunk]:
        """Return stored chunks (optionally scoped to a single doc_id)."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of indexed chunks."""

    @abstractmethod
    def clear(self) -> None:
        """Delete all records from the vector store."""


def _meta_to_chunk(meta: Dict[str, Any], text: str) -> Chunk:
    tags_raw = str(meta.get("tags", ""))
    tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
    return Chunk(
        chunk_id=str(meta.get("chunk_id", "")),
        doc_id=str(meta.get("doc_id", "")),
        doc_title=str(meta.get("doc_title", "")),
        filename=str(meta.get("filename", "")),
        text=text,
        chunk_index=int(meta.get("chunk_index", 0)),
        page_number=int(meta.get("page_number", 1)),
        section=str(meta.get("section", "")),
        department=str(meta.get("department", "General")),
        tags=tags,
        word_count=int(meta.get("word_count", len(text.split()))),
        char_count=int(meta.get("char_count", len(text))),
    )


class LocalNumpyVectorStore(BaseVectorStore):
    """Zero-dependency persistent exact-cosine vector store using NumPy + JSON."""

    backend_name = "local_numpy"

    def __init__(self, persist_dir: Path) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.persist_dir / "local_store_meta.json"
        self._vec_path = self.persist_dir / "local_store_vectors.npz"
        self._records: List[Dict[str, Any]] = []
        self._vectors: Optional[np.ndarray] = None
        self._load()

    def _load(self) -> None:
        if self._meta_path.exists():
            try:
                self._records = json.loads(self._meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load local vector metadata: %s", exc)
                self._records = []
        if self._vec_path.exists():
            try:
                data = np.load(self._vec_path)
                self._vectors = data["vectors"].astype(np.float32)
            except Exception as exc:
                logger.warning("Failed to load local vector matrix: %s", exc)
                self._vectors = None
        if self._vectors is not None and len(self._records) != self._vectors.shape[0]:
            self._records = []
            self._vectors = None

    def _save(self) -> None:
        self._meta_path.write_text(json.dumps(self._records, ensure_ascii=False), encoding="utf-8")
        if self._vectors is not None and self._vectors.size > 0:
            np.savez_compressed(self._vec_path, vectors=self._vectors)
        elif self._vec_path.exists():
            self._vec_path.unlink(missing_ok=True)

    def upsert(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        # If embedding dimension changed (e.g., TF-IDF refit or switched backend), replace store
        if self._vectors is not None and self._vectors.shape[1] != embeddings.shape[1]:
            logger.info("Embedding dimension changed (%d -> %d); resetting vector matrix.", self._vectors.shape[1], embeddings.shape[1])
            self._records = []
            self._vectors = None

        existing_idx = {r["meta"]["chunk_id"]: i for i, r in enumerate(self._records)}
        new_records: List[Dict[str, Any]] = []
        new_vecs: List[np.ndarray] = []

        for chunk, vec in zip(chunks, embeddings):
            entry = {"meta": chunk.to_metadata(), "text": chunk.text}
            if chunk.chunk_id in existing_idx:
                idx = existing_idx[chunk.chunk_id]
                self._records[idx] = entry
                if self._vectors is not None:
                    self._vectors[idx] = vec
            else:
                new_records.append(entry)
                new_vecs.append(vec)

        if new_records:
            self._records.extend(new_records)
            stacked = np.vstack(new_vecs).astype(np.float32)
            if self._vectors is None or self._vectors.size == 0:
                self._vectors = stacked
            else:
                self._vectors = np.vstack([self._vectors, stacked]).astype(np.float32)

        self._save()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        *,
        department: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], str, float]]:
        if not self._records or self._vectors is None or self._vectors.size == 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if q.shape[0] != self._vectors.shape[1]:
            return []

        sims = self._vectors @ q
        candidates: List[Tuple[int, float]] = []
        for idx, rec in enumerate(self._records):
            if _matches_filters(rec["meta"], department=department, doc_ids=doc_ids, tag=tag):
                candidates.append((idx, float(sims[idx])))

        candidates.sort(key=lambda x: x[1], reverse=True)
        out: List[Tuple[Dict[str, Any], str, float]] = []
        for idx, score in candidates[:top_k]:
            rec = self._records[idx]
            out.append((rec["meta"], rec["text"], max(0.0, score)))
        return out

    def delete_by_doc_id(self, doc_id: str) -> None:
        if not self._records:
            return
        keep_indices = [
            i for i, rec in enumerate(self._records) if rec["meta"].get("doc_id") != doc_id
        ]
        if len(keep_indices) == len(self._records):
            return
        self._records = [self._records[i] for i in keep_indices]
        if self._vectors is not None and keep_indices:
            self._vectors = self._vectors[keep_indices]
        else:
            self._vectors = None
        self._save()

    def get_all_chunks(self, doc_id: Optional[str] = None) -> List[Chunk]:
        chunks: List[Chunk] = []
        for rec in self._records:
            meta = rec["meta"]
            if doc_id and meta.get("doc_id") != doc_id:
                continue
            chunks.append(_meta_to_chunk(meta, rec["text"]))
        chunks.sort(key=lambda c: (c.doc_id, c.chunk_index))
        return chunks

    def count(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records = []
        self._vectors = None
        self._save()


class ChromaVectorStore(BaseVectorStore):
    """Persistent ChromaDB vector store with cosine distance."""

    backend_name = "chromadb"

    def __init__(self, persist_dir: Path, collection_name: str = "enterprise_knowledge") -> None:
        import chromadb

        self.persist_dir = Path(persist_dir) / "chroma"
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _recreate_collection(self) -> None:
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [c.to_metadata() for c in chunks]
        vecs = np.asarray(embeddings, dtype=np.float32).tolist()
        try:
            self._collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vecs)
        except Exception as exc:
            # Handle dimension mismatch cleanly (e.g., when switching embedding models)
            if "dimension" in str(exc).lower():
                logger.warning("Chroma embedding dimension mismatch; recreating collection.")
                self._recreate_collection()
                self._collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vecs)
            else:
                raise

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        *,
        department: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], str, float]]:
        total = self._collection.count()
        if total == 0:
            return []

        where_clauses: List[Dict[str, Any]] = []
        if department and department != "All":
            where_clauses.append({"department": department})
        if doc_ids:
            where_clauses.append({"doc_id": {"$in": doc_ids}})

        where: Optional[Dict[str, Any]] = None
        if len(where_clauses) == 1:
            where = where_clauses[0]
        elif len(where_clauses) > 1:
            where = {"$and": where_clauses}

        # Over-fetch slightly if tag filter is applied post-query
        fetch_k = min(total, top_k * 4 if (tag and tag != "All") else top_k)
        q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1).tolist()

        try:
            res = self._collection.query(
                query_embeddings=[q_vec],
                n_results=max(1, fetch_k),
                where=where,
                include=["metadatas", "documents", "distances"],
            )
        except Exception as exc:
            logger.warning("Chroma query failed: %s", exc)
            return []

        metas = (res.get("metadatas") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]

        results: List[Tuple[Dict[str, Any], str, float]] = []
        for meta, text, dist in zip(metas, docs, dists):
            if not _matches_filters(meta, department=department, doc_ids=doc_ids, tag=tag):
                continue
            # Cosine distance -> cosine similarity
            score = max(0.0, 1.0 - float(dist))
            results.append((meta, text, score))
            if len(results) >= top_k:
                break
        return results

    def delete_by_doc_id(self, doc_id: str) -> None:
        try:
            self._collection.delete(where={"doc_id": doc_id})
        except Exception as exc:
            logger.warning("Chroma delete failed for %s: %s", doc_id, exc)

    def get_all_chunks(self, doc_id: Optional[str] = None) -> List[Chunk]:
        if self._collection.count() == 0:
            return []
        kwargs: Dict[str, Any] = {"include": ["metadatas", "documents"]}
        if doc_id:
            kwargs["where"] = {"doc_id": doc_id}
        res = self._collection.get(**kwargs)
        metas = res.get("metadatas") or []
        docs = res.get("documents") or []
        chunks = [_meta_to_chunk(m, d) for m, d in zip(metas, docs)]
        chunks.sort(key=lambda c: (c.doc_id, c.chunk_index))
        return chunks

    def count(self) -> int:
        return int(self._collection.count())

    def clear(self) -> None:
        self._recreate_collection()


def create_vector_store(config: AppConfig) -> BaseVectorStore:
    """Create the configured vector store backend with safe local fallback."""
    choice = config.vector_store_backend.lower()
    if choice == "local":
        return LocalNumpyVectorStore(config.vector_dir)

    if choice == "chroma":
        return ChromaVectorStore(config.vector_dir)

    # Auto mode: prefer ChromaDB, gracefully fallback to LocalNumpyVectorStore
    try:
        store = ChromaVectorStore(config.vector_dir)
        logger.info("Initialized ChromaDB vector store at %s", store.persist_dir)
        return store
    except Exception as exc:
        logger.info("ChromaDB unavailable (%s); using local NumPy vector store.", exc)
        return LocalNumpyVectorStore(config.vector_dir)
