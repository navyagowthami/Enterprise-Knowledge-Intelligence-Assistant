"""Multi-format enterprise document loaders (PDF, DOCX, TXT, MD, CSV, JSON)."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import List, Tuple

from src.models import RawPage

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".json"}


def _decode_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _infer_title(filename: str, pages: List[RawPage]) -> str:
    if pages:
        first_lines = [ln.strip() for ln in pages[0].text.splitlines() if ln.strip()]
        if first_lines:
            first = first_lines[0]
            if first.startswith("#"):
                return first.lstrip("#").strip()[:120]
    stem = Path(filename).stem
    return re.sub(r"[_-]+", " ", stem).strip().title()


def _load_pdf(data: bytes) -> List[RawPage]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to parse PDF files. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(io.BytesIO(data))
    pages: List[RawPage] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = _clean_text(extracted)
        if cleaned:
            pages.append(RawPage(text=cleaned, page_number=idx))
    return pages


def _load_docx(data: bytes) -> List[RawPage]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required to parse DOCX files. Install it with: pip install python-docx"
        ) from exc

    doc = Document(io.BytesIO(data))
    blocks: List[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name:
            level = 2
            match = re.search(r"(\d+)", style_name)
            if match:
                level = min(int(match.group(1)), 4)
            blocks.append(f"{'#' * level} {txt}")
        else:
            blocks.append(txt)

    # Also capture table content as readable markdown rows
    for table in doc.tables:
        rows_txt: List[str] = []
        for row in table.rows:
            cells = [c.text.replace("\n", " ").strip() for c in row.cells]
            if any(cells):
                rows_txt.append(" | ".join(cells))
        if rows_txt:
            blocks.append("\n".join(rows_txt))

    joined = _clean_text("\n\n".join(blocks))
    return [RawPage(text=joined, page_number=1)] if joined else []


def _load_csv(data: bytes) -> List[RawPage]:
    text = _decode_bytes(data)
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        cleaned = _clean_text(text)
        return [RawPage(text=cleaned, page_number=1)] if cleaned else []

    rows_formatted: List[str] = []
    for i, row in enumerate(reader, start=1):
        pairs = [f"{k}: {v.strip()}" for k, v in row.items() if k and v and v.strip()]
        if pairs:
            rows_formatted.append(f"Record {i} — " + "; ".join(pairs))

    # Group rows into logical pages of 40 records for cleaner citations
    pages: List[RawPage] = []
    batch_size = 40
    for start in range(0, len(rows_formatted), batch_size):
        chunk_rows = rows_formatted[start : start + batch_size]
        page_num = (start // batch_size) + 1
        pages.append(RawPage(text="\n".join(chunk_rows), page_number=page_num))
    return pages


def _flatten_json(obj, prefix: str = "") -> List[str]:
    lines: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            lines.extend(_flatten_json(v, key))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                lines.append(f"--- {prefix}[{i}] ---")
                lines.extend(_flatten_json(item, f"{prefix}[{i}]"))
            else:
                lines.append(f"{prefix}[{i}]: {item}")
    else:
        lines.append(f"{prefix}: {obj}" if prefix else str(obj))
    return lines


def _load_json(data: bytes) -> List[RawPage]:
    raw_text = _decode_bytes(data)
    try:
        parsed = json.loads(raw_text)
        lines = _flatten_json(parsed)
        cleaned = _clean_text("\n".join(lines))
    except json.JSONDecodeError:
        cleaned = _clean_text(raw_text)
    return [RawPage(text=cleaned, page_number=1)] if cleaned else []


def load_document_bytes(filename: str, data: bytes) -> Tuple[List[RawPage], str, str]:
    """Load raw document bytes and return (pages, file_type, inferred_title)."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if suffix == ".pdf":
        pages = _load_pdf(data)
    elif suffix == ".docx":
        pages = _load_docx(data)
    elif suffix == ".csv":
        pages = _load_csv(data)
    elif suffix == ".json":
        pages = _load_json(data)
    else:
        text = _clean_text(_decode_bytes(data))
        pages = [RawPage(text=text, page_number=1)] if text else []

    if not pages:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")

    title = _infer_title(filename, pages)
    return pages, suffix.lstrip("."), title


def load_document_path(path: Path) -> Tuple[List[RawPage], str, str, bytes]:
    """Load document from disk and return (pages, file_type, inferred_title, raw_bytes)."""
    data = path.read_bytes()
    pages, file_type, title = load_document_bytes(path.name, data)
    return pages, file_type, title, data
