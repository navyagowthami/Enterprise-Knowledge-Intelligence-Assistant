"""Page 4: Usage Analytics & Automated RAG Evaluation Suite."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation.dataset import SAMPLE_EVAL_QUESTIONS
from src.evaluation.metrics import run_evaluation
from src.ui.styles import get_services, inject_theme, render_sidebar_status

st.set_page_config(page_title="Analytics & Eval | Enterprise RAG", page_icon="📊", layout="wide")
inject_theme()
services = get_services()
render_sidebar_status(services)

st.title("📊 Analytics & Automated Evaluation")
st.caption("Monitor query telemetry, grounding health, knowledge gaps, and benchmark Recall@K / MRR.")

tab_analytics, tab_eval = st.tabs(["📈 Usage Analytics", "🧪 RAG Evaluation Suite"])

with tab_analytics:
    stats = services.db.get_stats()
    logs = services.db.list_query_logs(limit=250)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Queries", stats["query_count"])
    c2.metric("Avg Latency", f"{stats['avg_latency_ms']:.0f} ms")
    c3.metric("Grounding Rate", f"{stats['grounding_rate'] * 100:.1f}%" if stats["query_count"] else "—")
    c4.metric("Feedback (👍 / 👎)", f"{stats['thumbs_up']} / {stats['thumbs_down']}")

    if not logs:
        st.info("No query logs recorded yet. Ask a few questions in **Chat Assistant** to populate analytics.")
    else:
        df_logs = pd.DataFrame(logs)
        col_a, col_b = st.columns(2)
        with col_a:
            # Top cited documents
            doc_counts = Counter()
            for docs in df_logs["cited_docs"]:
                for d in docs:
                    doc_counts[d] += 1
            if doc_counts:
                df_docs = pd.DataFrame(doc_counts.most_common(10), columns=["Document", "Citations"])
                fig = px.bar(
                    df_docs,
                    x="Citations",
                    y="Document",
                    orientation="h",
                    title="Most Frequently Cited Documents",
                    color="Citations",
                    color_continuous_scale="Blues",
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False, height=340)
                st.plotly_chart(fig, use_container_width=True)

        with col_b:
            fig_lat = px.histogram(
                df_logs,
                x="latency_ms",
                nbins=15,
                title="Query Latency Distribution (ms)",
                labels={"latency_ms": "Latency (ms)"},
                color_discrete_sequence=["#2563eb"],
            )
            fig_lat.update_layout(height=340)
            st.plotly_chart(fig_lat, use_container_width=True)

        st.markdown("#### Recent Query Log")
        display_cols = [
            "created_at",
            "query",
            "retrieval_mode",
            "provider",
            "latency_ms",
            "confidence",
            "grounded",
            "num_sources",
            "feedback",
        ]
        st.dataframe(
            df_logs[display_cols].rename(
                columns={
                    "created_at": "Timestamp",
                    "query": "Query",
                    "retrieval_mode": "Mode",
                    "provider": "Provider",
                    "latency_ms": "Latency (ms)",
                    "confidence": "Confidence",
                    "grounded": "Grounded",
                    "num_sources": "Sources",
                    "feedback": "Feedback",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Highlight low-confidence / ungrounded queries (knowledge gaps)
        gaps = df_logs[(df_logs["grounded"] == 0) | (df_logs["confidence"] < 0.35)]
        if not gaps.empty:
            st.markdown("#### Potential Knowledge Gaps (Ungrounded or Low-Confidence)")
            st.dataframe(
                gaps[["created_at", "query", "confidence", "department_filter"]],
                use_container_width=True,
                hide_index=True,
            )

with tab_eval:
    st.markdown(
        f"Run the built-in **{len(SAMPLE_EVAL_QUESTIONS)}-question golden benchmark** "
        "(aligned with the 4 sample enterprise documents) to measure retrieval and grounding quality."
    )
    ec1, ec2, ec3 = st.columns(3)
    eval_mode = ec1.selectbox("Retrieval Mode", ["hybrid", "vector", "bm25"], index=0)
    eval_k = ec2.slider("Evaluate Top-K", 1, 10, 5)
    eval_provider = ec3.selectbox("Provider", ["extractive", "default", "ollama", "openai", "gemini", "anthropic"], index=0)

    if st.button("▶️ Run Evaluation Suite", type="primary"):
        if services.db.get_stats()["doc_count"] == 0:
            st.warning("Load the enterprise sample documents first on the **Home** or **Knowledge Base** page.")
        else:
            with st.spinner("Running benchmark queries..."):
                report = run_evaluation(
                    services.rag,
                    retrieval_mode=eval_mode,
                    top_k=eval_k,
                    provider_override=None if eval_provider == "default" else eval_provider,
                    persist=True,
                )
            st.success(
                f"Eval complete: Recall@{report.top_k} = {report.recall_at_k * 100:.1f}% | "
                f"MRR = {report.mrr:.3f} | Keyword Coverage = {report.avg_keyword_coverage * 100:.1f}%"
            )

    runs = services.db.list_eval_runs(limit=10)
    if runs:
        latest = runs[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(f"Recall@{latest['top_k']}", f"{latest['recall_at_k'] * 100:.1f}%")
        m2.metric("MRR", f"{latest['mrr']:.3f}")
        m3.metric("Keyword Coverage", f"{latest['avg_keyword_coverage'] * 100:.1f}%")
        m4.metric("Grounding Rate", f"{latest['grounding_rate'] * 100:.1f}%")
        m5.metric("Avg Latency", f"{latest['avg_latency_ms']:.0f} ms")

        st.markdown("#### Latest Benchmark Question Breakdown")
        df_items = pd.DataFrame(latest["details"])
        if not df_items.empty:
            st.dataframe(
                df_items[
                    [
                        "eval_id",
                        "question",
                        "expected_doc",
                        "hit_at_k",
                        "reciprocal_rank",
                        "keyword_coverage",
                        "confidence",
                        "grounded",
                        "latency_ms",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        if len(runs) > 1:
            st.markdown("#### Evaluation Run History")
            df_hist = pd.DataFrame(
                [
                    {
                        "Run At": r["run_at"],
                        "Mode": r["retrieval_mode"],
                        "Top-K": r["top_k"],
                        "Provider": r["provider"],
                        "Recall@K": round(r["recall_at_k"], 3),
                        "MRR": round(r["mrr"], 3),
                        "Keywords": round(r["avg_keyword_coverage"], 3),
                        "Grounding": round(r["grounding_rate"], 3),
                        "Latency (ms)": round(r["avg_latency_ms"], 1),
                    }
                    for r in runs
                ]
            )
            st.dataframe(df_hist, use_container_width=True, hide_index=True)
