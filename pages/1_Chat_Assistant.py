"""Page 1: Citation-grounded Enterprise Chat Assistant."""

from __future__ import annotations

import html
from typing import Dict, List

import streamlit as st

from src.ui.styles import (
    confidence_badge_html,
    get_services,
    inject_theme,
    render_sidebar_status,
)

st.set_page_config(page_title="Chat Assistant | Enterprise RAG", page_icon="💬", layout="wide")
inject_theme()
services = get_services()
render_sidebar_status(services)

st.title("💬 Enterprise Chat Assistant")
st.caption("Ask questions across your indexed enterprise knowledge base with inline verifiable citations.")

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "feedback_sent" not in st.session_state:
    st.session_state.feedback_sent = {}

# Controls inside sidebar
with st.sidebar:
    st.markdown("### Query Controls")
    departments = ["All"] + services.db.get_departments()
    selected_dept = st.selectbox("Department Filter", departments, index=0)

    all_tags = ["All"] + services.retriever.get_all_tags()
    selected_tag = st.selectbox("Tag Filter", all_tags, index=0)

    all_docs = services.db.list_documents()
    doc_options = {f"{d.title} ({d.filename})": d.doc_id for d in all_docs}
    selected_doc_labels = st.multiselect("Restrict to Documents", list(doc_options.keys()))
    selected_doc_ids = [doc_options[lbl] for lbl in selected_doc_labels] if selected_doc_labels else None

    retrieval_mode = st.selectbox(
        "Retrieval Strategy",
        ["hybrid", "vector", "bm25"],
        index=0,
        help="Hybrid combines dense vector similarity + BM25 keyword matching via RRF.",
    )
    top_k = st.slider("Top-K Source Passages", min_value=2, max_value=10, value=services.config.top_k)
    use_reranker = st.checkbox("Enable Contextual Reranker", value=True)

    provider_choices = ["default", "extractive", "ollama", "openai", "gemini", "anthropic"]
    provider_sel = st.selectbox("Generation Provider", provider_choices, index=0)
    provider_override = None if provider_sel == "default" else provider_sel

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.chat_messages = []
        st.rerun()

# Prompt shortcuts when chat is empty
if not st.session_state.chat_messages:
    st.markdown("#### Suggested Enterprise Questions")
    suggestions = [
        "How many days of annual PTO do employees receive and what is the carryover limit?",
        "What is the minimum SSO password length and how fast must a lost laptop be reported?",
        "What is the SEV-1 incident response SLA and post-incident review deadline?",
        "What are the top three product pillars and NRR OKR in the Q4 2025 roadmap?",
    ]
    cols = st.columns(2)
    clicked_suggestion = None
    for idx, q in enumerate(suggestions):
        if cols[idx % 2].button(q, key=f"sug_{idx}", use_container_width=True):
            clicked_suggestion = q
else:
    clicked_suggestion = None


def _render_citations(citations: List[Dict]) -> None:
    if not citations:
        return
    with st.expander(f"📎 Sources & Evidence ({len(citations)} cited passages)", expanded=False):
        for c in citations:
            title = html.escape(str(c["doc_title"]))
            fname = html.escape(str(c["filename"]))
            dept = html.escape(str(c["department"]))
            section = html.escape(str(c["section"]))
            snippet = html.escape(str(c["snippet"]))
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        <strong>[{c['index']}] {title}</strong> &nbsp;·&nbsp;
                        <code>{fname}</code> &nbsp;·&nbsp;
                        Page {c['page_number']} &nbsp;·&nbsp;
                        Section: {section} &nbsp;·&nbsp;
                        <span class="badge badge-slate">{dept}</span>
                        <span class="badge badge-blue">score {c['score']:.2f}</span>
                    </div>
                    <div class="source-snippet">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# Render chat history
for idx, msg in enumerate(st.session_state.chat_messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            meta = msg.get("meta", {})
            if meta:
                badge = confidence_badge_html(meta.get("confidence", 0.0), meta.get("grounded", False))
                st.markdown(
                    f"{badge} "
                    f'<span class="badge badge-slate">{html.escape(meta.get("retrieval_mode", "hybrid"))}</span> '
                    f'<span class="badge badge-slate">{html.escape(meta.get("provider", "extractive"))}</span> '
                    f'<span class="badge badge-slate">{meta.get("latency_ms", 0.0):.0f} ms</span>',
                    unsafe_allow_html=True,
                )
            for w in msg.get("warnings", []):
                st.warning(w)
            _render_citations(msg.get("citations", []))

            log_id = meta.get("query_log_id")
            if log_id is not None:
                fb_val = st.session_state.feedback_sent.get(log_id)
                fc1, fc2, fc3 = st.columns([0.1, 0.1, 0.8])
                if fb_val is None:
                    if fc1.button("👍", key=f"up_{idx}_{log_id}", help="Helpful answer"):
                        services.db.record_feedback(log_id, 1)
                        st.session_state.feedback_sent[log_id] = 1
                        st.rerun()
                    if fc2.button("👎", key=f"dn_{idx}_{log_id}", help="Needs improvement"):
                        services.db.record_feedback(log_id, -1)
                        st.session_state.feedback_sent[log_id] = -1
                        st.rerun()
                else:
                    label = "👍 Feedback saved (helpful)" if fb_val == 1 else "👎 Feedback saved (flagged)"
                    fc3.caption(label)

# Chat input
user_query = st.chat_input("Ask a question about company policies, security SOPs, incidents, or roadmaps...")
active_query = clicked_suggestion or user_query

if active_query:
    if services.db.get_stats()["doc_count"] == 0:
        st.warning("No documents are indexed yet. Please visit the **Home** page to load sample docs or upload files in **Knowledge Base**.")
    else:
        st.session_state.chat_messages.append({"role": "user", "content": active_query})
        with st.spinner("Searching knowledge base and synthesizing cited answer..."):
            history_payload = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.chat_messages[:-1]
            ]
            resp = services.rag.answer(
                active_query,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                department=selected_dept if selected_dept != "All" else None,
                doc_ids=selected_doc_ids,
                tag=selected_tag if selected_tag != "All" else None,
                use_reranker=use_reranker,
                provider_override=provider_override,
                chat_history=history_payload,
                log_query=True,
            )

        st.session_state.chat_messages.append(
            {
                "role": "assistant",
                "content": resp.answer,
                "warnings": resp.warnings,
                "citations": [
                    {
                        "index": c.index,
                        "doc_title": c.doc_title,
                        "filename": c.filename,
                        "department": c.department,
                        "section": c.section,
                        "page_number": c.page_number,
                        "score": c.score,
                        "snippet": c.snippet,
                    }
                    for c in resp.citations
                ],
                "meta": {
                    "confidence": resp.confidence,
                    "grounded": resp.grounded,
                    "retrieval_mode": resp.retrieval_mode,
                    "provider": resp.provider,
                    "model": resp.model,
                    "latency_ms": resp.latency_ms,
                    "query_log_id": resp.query_log_id,
                },
            }
        )
        st.rerun()
