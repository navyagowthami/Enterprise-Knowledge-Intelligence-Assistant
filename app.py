"""Main Streamlit entrypoint — Enterprise Knowledge Intelligence Assistant."""

from __future__ import annotations

import streamlit as st

from src.ui.styles import get_services, inject_theme, render_sidebar_status

st.set_page_config(
    page_title="Enterprise Knowledge Intelligence Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
services = get_services()
render_sidebar_status(services)

stats = services.db.get_stats()
r_info = services.retriever.status_info

st.markdown(
    """
    <div class="hero-card">
        <h1>Enterprise Knowledge Intelligence Assistant</h1>
        <p>
            Hybrid Retrieval-Augmented Generation (Vector + BM25 + RRF Reranking) built for
            trustworthy, citation-grounded enterprise Q&amp;A. Runs 100% locally out of the box
            with optional Ollama, OpenAI, Gemini, or Anthropic synthesis.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Quick start banner when knowledge base is empty
if stats["doc_count"] == 0:
    st.info(
        "Your knowledge base is currently empty. Load the built-in enterprise sample "
        "documents (HR Policy, IT Security SOP, Incident Playbook, Q4 Product Roadmap) "
        "to test hybrid search, citations, and evaluation immediately."
    )
    if st.button("🚀 Load Enterprise Sample Documents", type="primary"):
        with st.spinner("Ingesting and indexing sample enterprise documents..."):
            summaries = services.ingestion.load_sample_documents()
            indexed = sum(1 for s in summaries if s.status == "indexed")
        st.success(f"Loaded and indexed {indexed} enterprise sample documents!")
        st.rerun()

# KPI Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Indexed Documents</div>
            <div class="kpi-value">{stats['doc_count']}</div>
            <div class="kpi-sub">{stats['dept_count']} department(s)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Knowledge Chunks</div>
            <div class="kpi-value">{r_info['vector_count']}</div>
            <div class="kpi-sub">Vector + BM25 indexed</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Queries Answered</div>
            <div class="kpi-value">{stats['query_count']}</div>
            <div class="kpi-sub">Avg {stats['avg_latency_ms']:.0f} ms latency</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c4:
    g_pct = f"{stats['grounding_rate'] * 100:.0f}%" if stats["query_count"] else "—"
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Grounding Rate</div>
            <div class="kpi-value">{g_pct}</div>
            <div class="kpi-sub">👍 {stats['thumbs_up']} / 👎 {stats['thumbs_down']} feedback</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("### Workspace Modules")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown(
        """<div class="feature-box">
            <h4>💬 Chat Assistant</h4>
            <p>Ask natural-language questions across company policies and playbooks with inline <code>[1]</code> citations, confidence badges, department filters, and feedback logging.</p>
        </div>""",
        unsafe_allow_html=True,
    )
with col_b:
    st.markdown(
        """<div class="feature-box">
            <h4>📚 Knowledge Base</h4>
            <p>Upload PDF, DOCX, Markdown, TXT, CSV, or JSON files with SHA-256 deduplication, metadata tagging, chunk inspection, and one-click re-indexing.</p>
        </div>""",
        unsafe_allow_html=True,
    )
with col_c:
    st.markdown(
        """<div class="feature-box">
            <h4>🔍 Document Explorer</h4>
            <p>Inspect and compare Vector Semantic, BM25 Lexical, and Hybrid RRF retrieval side-by-side to tune relevance and diagnose ranking quality.</p>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
col_d, col_e, col_f = st.columns(3)
with col_d:
    st.markdown(
        """<div class="feature-box">
            <h4>📊 Analytics &amp; Evaluation</h4>
            <p>Track query volume, latency, grounding rates, feedback trends, and run automated Recall@K / MRR benchmarks against golden QA pairs.</p>
        </div>""",
        unsafe_allow_html=True,
    )
with col_e:
    st.markdown(
        """<div class="feature-box">
            <h4>⚙️ Settings</h4>
            <p>Switch LLM providers (Local Extractive, Ollama, OpenAI, Gemini, Anthropic), tune chunking &amp; retrieval weights, and test connectivity.</p>
        </div>""",
        unsafe_allow_html=True,
    )
with col_f:
    st.markdown(
        """<div class="feature-box">
            <h4>🛡️ Zero-API Local Mode</h4>
            <p>Runs completely offline with zero external API keys using local embeddings, persistent vector + BM25 indices, and grounded extractive synthesis.</p>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("### Architecture Overview")
st.code(
    "Documents (PDF/DOCX/MD/TXT/CSV/JSON)\n"
    "   └─► Structure-Aware Chunker (section headers + overlap + SHA-256 dedup)\n"
    "         ├─► Dense Vector Store (ChromaDB / Local NumPy + FastEmbed / TF-IDF)\n"
    "         └─► Sparse Lexical Index (BM25Okapi)\n"
    "User Query ─► Hybrid Retriever (Vector + BM25 ─► Reciprocal Rank Fusion ─► Reranker)\n"
    "                  └─► Grounded Generator (Local Extractive | Ollama | OpenAI | Gemini | Anthropic)\n"
    "                        └─► Cited Answer + Confidence Score + SQLite Audit Log & Eval Suite",
    language="text",
)

# Show quick preview of indexed documents
docs = services.db.list_documents()
if docs:
    st.markdown("### Recently Indexed Documents")
    rows = [
        {
            "Title": d.title,
            "Filename": d.filename,
            "Department": d.department,
            "Type": d.file_type.upper(),
            "Pages": d.page_count,
            "Chunks": d.chunk_count,
            "Uploaded": d.uploaded_at,
        }
        for d in docs[:10]
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)
