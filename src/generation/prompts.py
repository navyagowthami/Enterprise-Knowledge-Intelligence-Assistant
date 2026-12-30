"""Grounded enterprise system prompts and context builders."""

from __future__ import annotations

from typing import Dict, List

from src.models import RetrievalResult

ENTERPRISE_SYSTEM_PROMPT = """You are an Enterprise Knowledge Intelligence Assistant.
Your job is to answer employee questions accurately, concisely, and strictly based on the provided internal source excerpts.

Rules you MUST follow:
1. Ground every factual statement in the provided sources. Cite sources inline using bracketed numbers such as [1], [2], matching the source headers below.
2. Never invent policies, numbers, dates, deadlines, or names that are not present in the sources.
3. If the provided sources do not contain enough information to answer the question, state clearly: "I could not find sufficient information in the indexed knowledge base to answer this question." and mention what related info (if any) was found.
4. Keep responses crisp, structured (use bullet points or short sections when helpful), and executive-ready.
5. When multiple sources conflict, highlight the discrepancy explicitly with citations.
"""


def build_context_block(chunks: List[RetrievalResult]) -> str:
    """Format retrieved chunks with numbered citation headers."""
    if not chunks:
        return "No relevant context retrieved."

    blocks: List[str] = []
    for idx, ch in enumerate(chunks, start=1):
        header = (
            f"[{idx}] Document: {ch.doc_title} | File: {ch.filename} | "
            f"Department: {ch.department} | Section: {ch.section or 'General'} | "
            f"Page: {ch.page_number} | Relevance: {ch.score:.2f}"
        )
        blocks.append(f"{header}\n{ch.text.strip()}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(
    query: str,
    chunks: List[RetrievalResult],
    chat_history: List[Dict[str, str]] | None = None,
) -> str:
    """Build the user message containing context, optional recent turns, and query."""
    context = build_context_block(chunks)
    history_text = ""
    if chat_history:
        recent = chat_history[-4:]
        turns = []
        for msg in recent:
            role = "User" if msg.get("role") == "user" else "Assistant"
            content = str(msg.get("content", "")).strip()
            if content:
                turns.append(f"{role}: {content[:500]}")
        if turns:
            history_text = "RECENT CONVERSATION:\n" + "\n".join(turns) + "\n\n"

    return (
        f"SOURCES:\n{context}\n\n"
        f"{history_text}"
        f"USER QUESTION:\n{query.strip()}\n\n"
        "Answer strictly using the SOURCES above and include inline citations like [1], [2]."
    )
