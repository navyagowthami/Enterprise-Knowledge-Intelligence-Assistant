"""Structure-aware recursive text chunking with section heading preservation."""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from src.models import Chunk, RawPage

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_UPPER_SECTION_RE = re.compile(r"^([A-Z][A-Z0-9\s&/\-:]{4,70})$")


def _split_by_sections(text: str, default_section: str = "") -> List[Tuple[str, str]]:
    """Split text into (section_title, section_body) tuples."""
    sections: List[Tuple[str, str]] = []
    current_section = default_section
    buffer: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        md_match = _HEADING_RE.match(stripped)
        if md_match:
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_section, body))
                buffer = []
            current_section = md_match.group(2).strip()
            buffer.append(stripped)
            continue

        if _UPPER_SECTION_RE.match(stripped) and not stripped.endswith("."):
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_section, body))
                buffer = []
            current_section = stripped.title()
            buffer.append(stripped)
            continue

        buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_section, body))

    return sections if sections else [(default_section, text.strip())]


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Recursively split text on paragraphs, lines, sentences, then words."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", "; ", " "]
    pieces: List[str] = [text]
    for sep in separators:
        next_pieces: List[str] = []
        changed = False
        for piece in pieces:
            if len(piece) <= chunk_size:
                next_pieces.append(piece)
                continue
            parts = piece.split(sep)
            if len(parts) == 1:
                next_pieces.append(piece)
                continue
            changed = True
            for i, p in enumerate(parts):
                suffix = sep if (sep.strip() == "" and i < len(parts) - 1) else (
                    sep if (sep in (". ", "; ") and i < len(parts) - 1) else ""
                )
                segment = (p + suffix).strip()
                if segment:
                    next_pieces.append(segment)
        pieces = next_pieces
        if changed and all(len(p) <= chunk_size for p in pieces):
            break

    # Final hard wrap fallback for extraordinarily long unbroken tokens
    bounded: List[str] = []
    for p in pieces:
        if len(p) <= chunk_size:
            bounded.append(p)
        else:
            step = max(1, chunk_size - chunk_overlap)
            for i in range(0, len(p), step):
                bounded.append(p[i : i + chunk_size].strip())

    # Merge adjacent small pieces into chunks up to chunk_size with overlap
    chunks: List[str] = []
    current = ""
    for piece in bounded:
        candidate = f"{current}\n\n{piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Carry overlap tail from previous chunk when possible
            overlap_prefix = ""
            if chunk_overlap > 0 and current:
                tail = current[-chunk_overlap:]
                # Align to word boundary
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) - 10:
                    tail = tail[space_idx + 1 :]
                overlap_prefix = tail.strip()
            combined = f"{overlap_prefix} {piece}".strip() if overlap_prefix else piece
            if len(combined) > chunk_size * 1.25:
                current = piece
            else:
                current = combined

    if current:
        chunks.append(current)

    return [c.strip() for c in chunks if c.strip()]


def chunk_pages(
    pages: List[RawPage],
    *,
    doc_id: str,
    doc_title: str,
    filename: str,
    department: str = "General",
    tags: Optional[List[str]] = None,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> List[Chunk]:
    """Convert extracted document pages into metadata-rich overlapping chunks."""
    tag_list = [t.strip() for t in (tags or []) if t.strip()]
    chunks: List[Chunk] = []
    chunk_index = 0
    active_section = ""

    for page in pages:
        page_sections = _split_by_sections(page.text, default_section=page.section or active_section)
        for sec_name, sec_body in page_sections:
            if sec_name:
                active_section = sec_name
            split_texts = _recursive_split(sec_body, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for piece in split_texts:
                chunk_id = f"{doc_id}_c{chunk_index:04d}"
                words = len(piece.split())
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_title=doc_title,
                        filename=filename,
                        text=piece,
                        chunk_index=chunk_index,
                        page_number=page.page_number,
                        section=active_section or "General",
                        department=department,
                        tags=tag_list,
                        word_count=words,
                        char_count=len(piece),
                    )
                )
                chunk_index += 1

    return chunks
