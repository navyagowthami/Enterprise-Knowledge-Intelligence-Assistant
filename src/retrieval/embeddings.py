"""Local & pluggable embedding engines with graceful offline fallback."""

from __future__ import annotations

import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

import httpx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import AppConfig

logger = logging.getLogger(__name__)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class BaseEmbedder(ABC):
    provider_name: str = "base"
    model_name: str = "unknown"
    is_stateful: bool = False  # True for corpus-fitted TF-IDF

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Embed a batch of document texts into float32 L2-normalized vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query into a float32 L2-normalized vector."""

    def fit_corpus(self, texts: List[str]) -> None:
        """Optional hook for corpus-fitted embedders (e.g., TF-IDF)."""


class FastEmbedEmbedder(BaseEmbedder):
    """Lightweight ONNX local embeddings via FastEmbed (no PyTorch required)."""

    provider_name = "fastembed"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = list(self._model.embed(texts))
        return _l2_normalize(np.vstack(vectors))

    def embed_query(self, query: str) -> np.ndarray:
        vectors = list(self._model.embed([query]))
        return _l2_normalize(np.asarray(vectors[0], dtype=np.float32))


class SentenceTransformerEmbedder(BaseEmbedder):
    """PyTorch-backed local embeddings via sentence-transformers."""

    provider_name = "sentence_transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vec = self._model.encode([query], show_progress_bar=False, normalize_embeddings=True)[0]
        return np.asarray(vec, dtype=np.float32)


class OllamaEmbedder(BaseEmbedder):
    """Local embeddings served by a running Ollama instance."""

    provider_name = "ollama"

    def __init__(self, base_url: str, model_name: str = "nomic-embed-text") -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        # Quick reachability check
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()

    def _embed_one(self, text: str) -> np.ndarray:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model_name, "prompt": text},
            )
            resp.raise_for_status()
            data = resp.json()
            return np.asarray(data["embedding"], dtype=np.float32)

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = [self._embed_one(t) for t in texts]
        return _l2_normalize(np.vstack(vectors))

    def embed_query(self, query: str) -> np.ndarray:
        return _l2_normalize(self._embed_one(query))


class TfidfEmbedder(BaseEmbedder):
    """Zero-download offline TF-IDF embedding backend persisted to disk."""

    provider_name = "tfidf"
    model_name = "sklearn-tfidf-word+bigram"
    is_stateful = True

    def __init__(self, persist_path: Optional[Path] = None, max_features: int = 4096) -> None:
        self.persist_path = Path(persist_path) if persist_path else None
        self.max_features = max_features
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._fitted = False
        self._load()

    def _build_vectorizer(self) -> TfidfVectorizer:
        return TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\-_]{1,}\b",
        )

    def _load(self) -> None:
        if self.persist_path and self.persist_path.exists():
            try:
                with self.persist_path.open("rb") as f:
                    obj = pickle.load(f)
                self._vectorizer = obj["vectorizer"]
                self._fitted = bool(obj.get("fitted", True))
            except Exception as exc:
                logger.warning("Failed to load TF-IDF vectorizer: %s", exc)
                self._vectorizer = None
                self._fitted = False

    def _save(self) -> None:
        if self.persist_path and self._vectorizer is not None and self._fitted:
            self.persist_path.parent.mkdir(parents=True, exist_ok=True)
            with self.persist_path.open("wb") as f:
                pickle.dump({"vectorizer": self._vectorizer, "fitted": self._fitted}, f)

    def fit_corpus(self, texts: List[str]) -> None:
        clean = [t for t in texts if t and t.strip()]
        if not clean:
            self._vectorizer = None
            self._fitted = False
            if self.persist_path and self.persist_path.exists():
                self.persist_path.unlink(missing_ok=True)
            return
        self._vectorizer = self._build_vectorizer()
        try:
            self._vectorizer.fit(clean)
        except ValueError:
            # Handle edge case where all tokens are stop words
            self._vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=(1, 1),
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
            )
            self._vectorizer.fit(clean)
        self._fitted = True
        self._save()

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if not self._fitted or self._vectorizer is None:
            self.fit_corpus(texts)
        mat = self._vectorizer.transform(texts)
        mat = normalize(mat, norm="l2", axis=1)
        return mat.toarray().astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not self._fitted or self._vectorizer is None:
            return np.zeros((1,), dtype=np.float32)
        vec = self._vectorizer.transform([query])
        vec = normalize(vec, norm="l2", axis=1)
        return vec.toarray()[0].astype(np.float32)


def create_embedder(config: AppConfig) -> BaseEmbedder:
    """Instantiate the best available embedding backend according to config."""
    choice = config.embedding_provider.lower()

    if choice == "tfidf":
        return TfidfEmbedder(persist_path=config.tfidf_path)

    if choice == "fastembed":
        return FastEmbedEmbedder(config.embedding_model)

    if choice == "sentence_transformers":
        return SentenceTransformerEmbedder(config.sentence_transformers_model)

    if choice == "ollama":
        return OllamaEmbedder(config.ollama_base_url, config.ollama_embed_model)

    # Auto mode: try FastEmbed -> sentence-transformers -> TF-IDF offline fallback
    for factory in (
        lambda: FastEmbedEmbedder(config.embedding_model),
        lambda: SentenceTransformerEmbedder(config.sentence_transformers_model),
    ):
        try:
            embedder = factory()
            logger.info("Initialized embedding provider: %s (%s)", embedder.provider_name, embedder.model_name)
            return embedder
        except Exception as exc:
            logger.info("Embedding backend unavailable, trying next fallback: %s", exc)

    logger.info("Using offline TF-IDF embedding fallback.")
    return TfidfEmbedder(persist_path=config.tfidf_path)
