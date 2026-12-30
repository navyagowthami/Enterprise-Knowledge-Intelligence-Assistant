"""Centralized configuration for the Enterprise Knowledge Intelligence Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)


def _resolve_path(env_key: str, default: str) -> Path:
    raw = os.getenv(env_key, default)
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


def _get_int(env_key: str, default: int) -> int:
    try:
        return int(os.getenv(env_key, str(default)))
    except ValueError:
        return default


def _get_float(env_key: str, default: float) -> float:
    try:
        return float(os.getenv(env_key, str(default)))
    except ValueError:
        return default


@dataclass
class AppConfig:
    """Application settings loaded from environment variables with safe local defaults."""

    app_name: str = field(
        default_factory=lambda: os.getenv(
            "APP_NAME", "Enterprise Knowledge Intelligence Assistant"
        )
    )
    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    storage_dir: Path = field(default_factory=lambda: _resolve_path("STORAGE_DIR", "./storage"))
    data_dir: Path = field(default_factory=lambda: _resolve_path("DATA_DIR", "./data"))
    sample_docs_dir: Path = field(
        default_factory=lambda: _resolve_path("SAMPLE_DOCS_DIR", "./data/sample_docs")
    )

    # Embeddings
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    )
    sentence_transformers_model: str = field(
        default_factory=lambda: os.getenv(
            "SENTENCE_TRANSFORMERS_MODEL", "all-MiniLM-L6-v2"
        ).strip()
    )
    ollama_embed_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
    )

    # Vector store
    vector_store_backend: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "auto").strip().lower()
    )

    # Chunking
    chunk_size: int = field(default_factory=lambda: max(200, _get_int("CHUNK_SIZE", 700)))
    chunk_overlap: int = field(default_factory=lambda: max(0, _get_int("CHUNK_OVERLAP", 120)))

    # Retrieval
    top_k: int = field(default_factory=lambda: max(1, _get_int("TOP_K", 5)))
    vector_weight: float = field(default_factory=lambda: _get_float("VECTOR_WEIGHT", 0.6))
    bm25_weight: float = field(default_factory=lambda: _get_float("BM25_WEIGHT", 0.4))
    rrf_k: int = field(default_factory=lambda: max(1, _get_int("RRF_K", 60)))
    min_relevance_score: float = field(
        default_factory=lambda: _get_float("MIN_RELEVANCE_SCORE", 0.12)
    )

    # LLM Generation
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "extractive").strip().lower()
    )
    llm_temperature: float = field(default_factory=lambda: _get_float("LLM_TEMPERATURE", 0.1))
    llm_max_tokens: int = field(default_factory=lambda: max(128, _get_int("LLM_MAX_TOKENS", 900)))

    # Ollama
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        .strip()
        .rstrip("/")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2").strip()
    )

    # OpenAI
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    )
    openai_base_url: str = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        .strip()
        .rstrip("/")
    )

    # Gemini
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    )

    # Anthropic
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "").strip()
    )
    anthropic_model: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest").strip()
    )

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            self.chunk_overlap = max(0, self.chunk_size // 4)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        (self.storage_dir / "uploads").mkdir(parents=True, exist_ok=True)
        self.vector_dir.mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "knowledge_hub.db"

    @property
    def vector_dir(self) -> Path:
        return self.storage_dir / "vector_store"

    @property
    def bm25_path(self) -> Path:
        return self.storage_dir / "bm25_index.pkl"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    @property
    def tfidf_path(self) -> Path:
        return self.storage_dir / "tfidf_embedder.pkl"

    def to_safe_dict(self) -> Dict[str, Any]:
        """Return configuration dictionary with secrets masked."""
        return {
            "app_name": self.app_name,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "vector_store_backend": self.vector_store_backend,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "vector_weight": self.vector_weight,
            "bm25_weight": self.bm25_weight,
            "llm_provider": self.llm_provider,
            "ollama_base_url": self.ollama_base_url,
            "ollama_model": self.ollama_model,
            "openai_model": self.openai_model,
            "openai_key_configured": bool(self.openai_api_key),
            "gemini_model": self.gemini_model,
            "gemini_key_configured": bool(self.gemini_api_key),
            "anthropic_model": self.anthropic_model,
            "anthropic_key_configured": bool(self.anthropic_api_key),
        }


DEPARTMENTS = [
    "General",
    "Human Resources",
    "IT & Security",
    "Engineering",
    "Product",
    "Finance & Legal",
    "Sales & Operations",
]
