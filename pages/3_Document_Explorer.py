"""Page 3: Hybrid vs Vector vs BM25 Retrieval Explorer."""

from __future__ import annotations

import html
import re

import pandas as pd
import streamlit as st

from src.retrieval.bm25_index import tokenize
from src.ui.styles import get_services, inject_theme, render_sidebar_status

st.set_page_config(page_title="Document Explorer | Enterprise RAG", page_icon="🔍", layout="wide")
inject_theme()
services = get_services()
render_sidebar_status(services)

st.title("🔍 Retrieval & Document Explorer")
st.caption("Compare dense Vector search, sparse BM25 lexical matching, and Hybrid RRF reranking side-by-side.")


def _highlight_terms(text: str, query: str) -> str:
    escaped = html.escape(text)
    terms = sorted(set(tokenize(query)), key=len, reverse=True)
    for term in terms:
        if len(term) < 2:
            continue
        pattern = re.compile(r"\b(" + re.escape(html.escape(term)) + r")\b", re.IGNORECASE)
        escaped = pattern.sub(r"<mark style='background:#fef08a;color:#0f172a;padding:0 2px;border-radius:2px;'>\1</mark>", escaped)
    return escaped


query = st.text_input(
    "Search Query",
    placeholder="Try: SEV-1 incident SLA 15 minutes, or: corporate laptop stolen 2 hours",
)

c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
with c1:
    dept = st.selectbox("Department", ["All"] + services.db.get_departments())
with c2:
    top_k = st.slider("Top-K Results", 2, 12, 5)
with c3:
    vw = st.slider("Vector Weight", 0.0, 1.0, float(services.config.vector_weight), 0.1)
with c4:
    bw = round(1.0 - vw, 2)
    st.metric("BM25 Weight", f"{bw:.1f}")

compare_mode = st.checkbox("Compare Vector vs BM25 vs Hybrid side-by-side", value=True)

if query.strip():
    dept_arg = dept if dept != "All" else None
    if compare_mode:
        vec_res = services.retriever.retrieve(query, top_k=top_k, mode="vector", department=dept_arg)
        bm25_res = services.retriever.retrieve(query, top_k=top_k, mode="bm25", department=dept_arg)
        hyb_res = services.retriever.retrieve(
            query,
            top_k=top_k,
            mode="hybrid",
            department=dept_arg,
            vector_weight=vw,
            bm25_weight=bw,
            use_reranker=True,
        )

        col_h, col_v, col_b = st.columns(3)
        for col, title, items in (
            (col_h, "Hybrid RRF + Rerank", hyb_res),
            (col_v, "Dense Vector Only", vec_res),
            (col_b, "BM25 Lexical Only", bm25_res),
        ):
            with col:
                st.markdown(f"#### {title}")
                if not items:
                    st.info("No hits.")
                    continue
                for rank, r in enumerate(items, start=1):
                    snippet = r.text[:260] + ("..." if len(r.text) > 260 else "")
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-meta">
                                <strong>#{rank} {html.escape(r.doc_title)}</strong><br/>
                                <code>{html.escape(r.filename)}</code> · p.{r.page_number} ·
                                <span class="badge badge-blue">{r.score:.3f}</span>
                            </div>
                            <div class="source-snippet">{_highlight_terms(snippet, query)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        if hyb_res:
            st.markdown("### Hybrid Score Breakdown")
            df = pd.DataFrame(
                [
                    {
                        "Rank": i,
                        "Document": r.doc_title,
                        "Section": r.section,
                        "Page": r.page_number,
                        "Final Score": round(r.score, 4),
                        "RRF": round(r.rrf_score, 4),
                        "Vector": round(r.vector_score, 4),
                        "BM25": round(r.bm25_score, 4),
                        "Vec Rank": r.vector_rank or "-",
                        "BM25 Rank": r.bm25_rank or "-",
                    }
                    for i, r in enumerate(hyb_res, start=1)
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        results = services.retriever.retrieve(
            query,
            top_k=top_k,
            mode="hybrid",
            department=dept_arg,
            vector_weight=vw,
            bm25_weight=bw,
            use_reranker=True,
        )
        for i, r in enumerate(results, start=1):
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        <strong>#{i} {html.escape(r.doc_title)}</strong> ·
                        <code>{html.escape(r.filename)}</code> · Section: {html.escape(r.section)} · Page {r.page_number}
                        <span class="badge badge-blue">Final {r.score:.3f}</span>
                        <span class="badge badge-slate">Vec {r.vector_score:.3f}</span>
                        <span class="badge badge-slate">BM25 {r.bm25_score:.3f}</span>
                    </div>
                    <div class="source-snippet">{_highlight_terms(r.text, query)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
else:
    st.info("Enter a query above to inspect how Vector, BM25, and Hybrid RRF rank your enterprise chunks.")
