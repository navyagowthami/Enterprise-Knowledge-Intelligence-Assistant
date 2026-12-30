"""Page 5: Settings, LLM Provider Configuration & Diagnostics."""

from __future__ import annotations

import json

import streamlit as st

from src.generation.providers import check_ollama_status
from src.ui.styles import clear_service_cache, get_services, inject_theme, render_sidebar_status

st.set_page_config(page_title="Settings | Enterprise RAG", page_icon="⚙️", layout="wide")
inject_theme()
services = get_services()
render_sidebar_status(services)

st.title("⚙️ Settings & Diagnostics")
st.caption("Configure runtime RAG parameters, verify LLM providers, export logs, or reset storage.")

cfg = services.config

tab_cfg, tab_diag, tab_danger = st.tabs(["🎛️ Runtime Tuning", "🔌 Provider Diagnostics", "🗄️ Data & Reset"])

with tab_cfg:
    st.markdown("#### Active Retrieval & Chunking Parameters")
    with st.form("runtime_cfg_form"):
        c1, c2 = st.columns(2)
        with c1:
            new_llm = st.selectbox(
                "Default LLM Provider",
                ["extractive", "ollama", "openai", "gemini", "anthropic"],
                index=["extractive", "ollama", "openai", "gemini", "anthropic"].index(cfg.llm_provider)
                if cfg.llm_provider in ("extractive", "ollama", "openai", "gemini", "anthropic")
                else 0,
            )
            new_top_k = st.slider("Default Top-K", 1, 12, int(cfg.top_k))
            new_vw = st.slider("Default Vector Weight", 0.0, 1.0, float(cfg.vector_weight), 0.05)
            new_bw = round(1.0 - new_vw, 2)
            st.caption(f"Corresponding BM25 weight: **{new_bw:.2f}**")
        with c2:
            new_chunk = st.number_input("Chunk Size (chars)", min_value=200, max_value=2000, value=int(cfg.chunk_size), step=50)
            new_overlap = st.number_input("Chunk Overlap (chars)", min_value=0, max_value=500, value=int(cfg.chunk_overlap), step=20)
            new_min_score = st.slider("Min Relevance Threshold", 0.0, 0.8, float(cfg.min_relevance_score), 0.02)

        submitted = st.form_submit_button("Apply Runtime Settings", type="primary")
        if submitted:
            cfg.llm_provider = new_llm
            cfg.top_k = int(new_top_k)
            cfg.vector_weight = float(new_vw)
            cfg.bm25_weight = float(new_bw)
            cfg.chunk_size = int(new_chunk)
            cfg.chunk_overlap = min(int(new_overlap), int(new_chunk) // 2)
            cfg.min_relevance_score = float(new_min_score)
            st.success("Runtime settings updated! Re-index documents in **Knowledge Base** if you changed chunk size/overlap.")

    st.markdown("#### Current Safe Configuration Snapshot")
    st.json(cfg.to_safe_dict())

with tab_diag:
    st.markdown("#### Local Backend Status")
    st.json(services.retriever.status_info)

    st.markdown("#### Ollama Local LLM Check")
    st.caption(f"Endpoint: `{cfg.ollama_base_url}` · Configured model: `{cfg.ollama_model}`")
    if st.button("🔌 Test Ollama Connection"):
        ok, models, msg = check_ollama_status(cfg.ollama_base_url)
        if ok:
            st.success(msg)
            if models:
                st.write("Available models:", ", ".join(f"`{m}`" for m in models))
        else:
            st.warning(msg)

    st.markdown("#### Cloud LLM Keys (loaded from `.env`)")
    k1, k2, k3 = st.columns(3)
    k1.metric("OpenAI Key", "Configured" if cfg.openai_api_key else "Not set", cfg.openai_model)
    k2.metric("Gemini Key", "Configured" if cfg.gemini_api_key else "Not set", cfg.gemini_model)
    k3.metric("Anthropic Key", "Configured" if cfg.anthropic_api_key else "Not set", cfg.anthropic_model)
    st.caption("To configure API keys permanently, copy `.env.example` to `.env` and restart Streamlit.")

with tab_danger:
    st.markdown("#### Export Query Logs")
    logs = services.db.list_query_logs(limit=1000)
    st.download_button(
        "⬇️ Download Query Logs (JSON)",
        data=json.dumps(logs, indent=2),
        file_name="enterprise_rag_query_logs.json",
        mime="application/json",
        disabled=not logs,
    )

    st.divider()
    st.markdown("#### Reset Knowledge Base")
    st.warning("This permanently removes all indexed documents, vectors, BM25 records, query logs, and eval runs.")
    confirm = st.checkbox("I understand this will clear all local knowledge base data.")
    if st.button("🧨 Reset All Data", type="secondary", disabled=not confirm):
        services.retriever.clear()
        services.db.reset_all()
        for f in services.config.uploads_dir.glob("*"):
            if f.is_file():
                f.unlink(missing_ok=True)
        clear_service_cache()
        st.success("All local data has been reset.")
        st.rerun()
