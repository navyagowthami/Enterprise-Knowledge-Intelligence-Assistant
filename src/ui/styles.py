"""Shared Streamlit UI styling, cached backend services, and sidebar status widget."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import streamlit as st

from src.config import AppConfig
from src.generation.engine import RAGEngine
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.retriever import HybridRetriever
from src.storage.metadata_db import MetadataDB


@dataclass
class AppServices:
    config: AppConfig
    db: MetadataDB
    retriever: HybridRetriever
    ingestion: IngestionPipeline
    rag: RAGEngine


@st.cache_resource(show_spinner="Initializing Knowledge Intelligence Engine...")
def get_services() -> AppServices:
    config = AppConfig()
    db = MetadataDB(config.db_path)
    retriever = HybridRetriever(config)
    ingestion = IngestionPipeline(config=config, db=db, retriever=retriever)
    rag = RAGEngine(config=config, retriever=retriever, db=db)
    return AppServices(
        config=config,
        db=db,
        retriever=retriever,
        ingestion=ingestion,
        rag=rag,
    )


def clear_service_cache() -> None:
    get_services.clear()


CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d4ed8 100%);
        color: #f8fafc;
        padding: 1.8rem 2.1rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.16);
    }
    .hero-card h1 {
        color: #ffffff;
        margin: 0 0 0.45rem 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #cbd5e1;
        margin: 0;
        font-size: 1.02rem;
        line-height: 1.5;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-top: 0.25rem;
    }
    .badge-blue { background: #dbeafe; color: #1e40af; }
    .badge-green { background: #dcfce7; color: #166534; }
    .badge-amber { background: #fef3c7; color: #92400e; }
    .badge-red { background: #fee2e2; color: #991b1b; }
    .badge-slate { background: #e2e8f0; color: #334155; }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.15rem;
    }
    .source-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.65rem;
    }
    .source-meta {
        font-size: 0.8rem;
        color: #475569;
        margin-bottom: 0.35rem;
    }
    .source-snippet {
        font-size: 0.88rem;
        color: #1e293b;
        line-height: 1.48;
    }
    .feature-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    .feature-box h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
    }
    .feature-box p {
        margin: 0;
        color: #475569;
        font-size: 0.9rem;
        line-height: 1.45;
    }
    @media (prefers-color-scheme: dark) {
        .kpi-card, .feature-box, .source-card {
            background: rgba(30, 41, 59, 0.72);
            border-color: rgba(148, 163, 184, 0.25);
        }
        .kpi-value, .feature-box h4 { color: #f1f5f9; }
        .kpi-label, .kpi-sub, .feature-box p, .source-meta { color: #cbd5e1; }
        .source-snippet { color: #e2e8f0; }
    }
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_sidebar_status(services: AppServices) -> None:
    info: Dict = services.retriever.status_info
    stats = services.db.get_stats()
    with st.sidebar:
        st.markdown("### System Status")
        st.caption(
            f"**Documents:** {stats['doc_count']} &nbsp;|&nbsp; **Chunks:** {info['vector_count']}"
        )
        st.caption(f"**Embeddings:** `{info['embedding_provider']}`")
        st.caption(f"**Model:** `{info['embedding_model']}`")
        st.caption(f"**Vector Store:** `{info['vector_backend']}`")
        st.caption(f"**LLM Mode:** `{services.config.llm_provider}`")
        st.divider()
        st.caption("Hybrid RAG: Vector + BM25 + RRF Reranking")


def confidence_badge_html(score: float, grounded: bool) -> str:
    pct = int(round(score * 100))
    if grounded and score >= 0.55:
        cls, label = "badge-green", f"Grounded · {pct}% conf"
    elif grounded:
        cls, label = "badge-blue", f"Cited · {pct}% conf"
    else:
        cls, label = "badge-amber", f"Low evidence · {pct}% conf"
    return f'<span class="badge {cls}">{label}</span>'
