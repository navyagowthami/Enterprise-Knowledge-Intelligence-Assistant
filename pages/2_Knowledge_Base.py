"""Page 2: Enterprise Knowledge Base ingestion & management."""

from __future__ import annotations

import streamlit as st

from src.config import DEPARTMENTS
from src.ingestion.loaders import SUPPORTED_EXTENSIONS
from src.ui.styles import get_services, inject_theme, render_sidebar_status

st.set_page_config(page_title="Knowledge Base | Enterprise RAG", page_icon="📚", layout="wide")
inject_theme()
services = get_services()
render_sidebar_status(services)

st.title("📚 Knowledge Base Management")
st.caption("Upload, tag, deduplicate, inspect chunks, re-index, and manage enterprise documents.")

tab_upload, tab_manage, tab_chunks = st.tabs(
    ["⬆️ Upload & Ingest", "🗂️ Document Registry", "🧩 Chunk Inspector"]
)

with tab_upload:
    c_left, c_right = st.columns([2, 1])
    with c_left:
        supported_list = [ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)]
        uploaded_files = st.file_uploader(
            "Upload Enterprise Documents",
            type=supported_list,
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, TXT, MD, CSV, JSON. Duplicates are detected via SHA-256 hash.",
        )
        department = st.selectbox("Assign Department", DEPARTMENTS, index=0)
        tags_raw = st.text_input("Tags (comma-separated)", placeholder="e.g., policy, 2025, onboarding")
        overwrite = st.checkbox("Overwrite if identical file already exists", value=False)

        if st.button("📥 Ingest Selected Files", type="primary", disabled=not uploaded_files):
            tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
            progress = st.progress(0)
            results = []
            for idx, uf in enumerate(uploaded_files, start=1):
                summary = services.ingestion.ingest_bytes(
                    uf.name,
                    uf.getvalue(),
                    department=department,
                    tags=tags,
                    overwrite=overwrite,
                )
                results.append(summary)
                progress.progress(idx / len(uploaded_files))

            for res in results:
                if res.status == "indexed":
                    st.success(f"**{res.filename}** — {res.message}")
                elif res.status == "skipped_duplicate":
                    st.info(f"**{res.filename}** — Skipped duplicate: {res.message}")
                else:
                    st.error(f"**{res.filename}** — Failed: {res.message}")
            st.rerun()

    with c_right:
        st.markdown("#### Quick Bootstrap")
        st.write(
            "Load the 4 realistic enterprise sample documents (HR Leave Policy, IT Security SOP, "
            "Engineering Incident Playbook, and Q4 2025 Product Roadmap)."
        )
        if st.button("🚀 Load Sample Documents", use_container_width=True):
            with st.spinner("Ingesting sample docs..."):
                summaries = services.ingestion.load_sample_documents(overwrite=False)
            indexed = sum(1 for s in summaries if s.status == "indexed")
            skipped = sum(1 for s in summaries if s.status == "skipped_duplicate")
            st.success(f"Done: {indexed} indexed, {skipped} already present.")
            st.rerun()

        st.divider()
        st.markdown("#### Maintenance")
        st.caption(
            f"Current chunking: **{services.config.chunk_size}** chars "
            f"(overlap **{services.config.chunk_overlap}**)"
        )
        if st.button("🔄 Re-index All Documents", use_container_width=True):
            with st.spinner("Re-chunking and rebuilding vector + BM25 indices..."):
                summaries = services.ingestion.reindex_all()
            ok = sum(1 for s in summaries if s.status == "indexed")
            st.success(f"Re-indexed {ok} document(s).")
            st.rerun()

with tab_manage:
    dept_filter = st.selectbox("Filter by Department", ["All"] + services.db.get_departments())
    docs = services.db.list_documents(department=dept_filter)

    if not docs:
        st.info("No documents found for the selected filter.")
    else:
        rows = [
            {
                "Doc ID": d.doc_id,
                "Title": d.title,
                "Filename": d.filename,
                "Department": d.department,
                "Tags": ", ".join(d.tags),
                "Type": d.file_type.upper(),
                "Pages": d.page_count,
                "Chunks": d.chunk_count,
                "Size (KB)": round(d.file_size_bytes / 1024, 1),
                "Uploaded": d.uploaded_at,
            }
            for d in docs
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)

        st.markdown("#### Delete Document")
        del_map = {f"{d.title} ({d.filename}) [{d.doc_id}]": d.doc_id for d in docs}
        chosen_del = st.selectbox("Select document to remove", list(del_map.keys()))
        if st.button("🗑️ Delete Selected Document", type="secondary"):
            target_id = del_map[chosen_del]
            if services.ingestion.delete_document(target_id):
                st.success(f"Deleted `{target_id}` from SQLite, vector store, and BM25 index.")
                st.rerun()
            else:
                st.error("Failed to delete document.")

with tab_chunks:
    all_docs = services.db.list_documents()
    if not all_docs:
        st.info("Upload or load documents to inspect their indexed chunks.")
    else:
        inspect_map = {f"{d.title} ({d.chunk_count} chunks)": d.doc_id for d in all_docs}
        selected_label = st.selectbox("Select Document", list(inspect_map.keys()))
        chunks = services.ingestion.get_document_chunks(inspect_map[selected_label])
        st.caption(f"Showing {len(chunks)} indexed chunk(s).")
        for ch in chunks:
            header = (
                f"Chunk #{ch.chunk_index} · Page {ch.page_number} · "
                f"Section: {ch.section} · {ch.word_count} words"
            )
            with st.expander(header):
                st.text(ch.text)
                st.caption(f"`{ch.chunk_id}` · Tags: {', '.join(ch.tags) or 'none'}")
