"""Persistent BM25 lexical search index for hybrid enterprise retrieval."""

from __future__ import annotations

import logging
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.models import Chunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")
_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "will", "with", "what", "when", "where", "who", "how",
    "can", "could", "should", "would", "do", "does", "did", "we", "our", "you",
}


def tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """Enterprise-friendly tokenizer preserving codes like SEV-1, MFA, SOC-2, Q4."""
    raw = _TOKEN_RE.findall(text.lower())
    tokens: List[str] = []
    for tok in raw:
        if len(tok) <= 1 and not tok.isdigit():
            continue
        if drop_stopwords and tok in _STOP_WORDS:
            continue
        tokens.append(tok)
        # Also index sub-parts of hyphenated/underscored identifiers (e.g., sev-1 -> sev, 1)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if len(part) > 1 and (not drop_stopwords or part not in _STOP_WORDS):
                    tokens.append(part)
    return tokens


class BM25Index:
    """Persistent lexical BM25 index (uses rank_bm25 when available, else built-in BM25)."""

    def __init__(self, persist_path: Path) -> None:
        self.persist_path = Path(persist_path)
        self._records: List[Dict[str, Any]] = []
        self._tokenized_corpus: List[List[str]] = []
        self._bm25 = None
        self._use_rank_bm25 = False
        try:
            from rank_bm25 import BM25Okapi  # noqa: F401
            self._use_rank_bm25 = True
        except ImportError:
            self._use_rank_bm25 = False
        self._load()

    def _rebuild_model(self) -> None:
        if not self._tokenized_corpus:
            self._bm25 = None
            return
        if self._use_rank_bm25:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        try:
            with self.persist_path.open("rb") as f:
                payload = pickle.load(f)
            self._records = payload.get("records", [])
            self._tokenized_corpus = payload.get("tokens", [])
            self._rebuild_model()
        except Exception as exc:
            logger.warning("Failed to load BM25 index: %s", exc)
            self._records = []
            self._tokenized_corpus = []
            self._bm25 = None

    def _save(self) -> None:
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        with self.persist_path.open("wb") as f:
            pickle.dump(
                {"records": self._records, "tokens": self._tokenized_corpus},
                f,
            )

    def add_chunks(self, chunks: List[Chunk]) -> None:
        if not chunks:
            return
        existing_idx = {r["meta"]["chunk_id"]: i for i, r in enumerate(self._records)}
        for chunk in chunks:
            # Boost title & section terms in lexical index
            rich_text = f"{chunk.doc_title} {chunk.section} {chunk.text}"
            tokens = tokenize(rich_text)
            entry = {"meta": chunk.to_metadata(), "text": chunk.text}
            if chunk.chunk_id in existing_idx:
                idx = existing_idx[chunk.chunk_id]
                self._records[idx] = entry
                self._tokenized_corpus[idx] = tokens
            else:
                self._records.append(entry)
                self._tokenized_corpus.append(tokens)
        self._rebuild_model()
        self._save()

    def _fallback_scores(self, query_tokens: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
        n_docs = len(self._tokenized_corpus)
        if n_docs == 0 or not query_tokens:
            return [0.0] * n_docs
        doc_lens = [len(d) for d in self._tokenized_corpus]
        avgdl = sum(doc_lens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for doc in self._tokenized_corpus:
            for t in set(doc):
                df[t] += 1
        scores: List[float] = []
        for idx, doc in enumerate(self._tokenized_corpus):
            tf = Counter(doc)
            dl = doc_lens[idx]
            score = 0.0
            for t in query_tokens:
                if t not in tf:
                    continue
                idf = math.log(1 + (n_docs - df[t] + 0.5) / (df[t] + 0.5))
                freq = tf[t]
                denom = freq + k1 * (1 - b + b * (dl / max(avgdl, 1e-6)))
                score += idf * ((freq * (k1 + 1)) / denom)
            scores.append(score)
        return scores

    def search(
        self,
        query: str,
        top_k: int = 10,
        *,
        department: Optional[str] = None,
        doc_ids: Optional[List[str]] = None,
        tag: Optional[str] = None,
    ) -> List[Tuple[Dict[str, Any], str, float]]:
        if not self._records:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        if self._bm25 is not None:
            raw_scores = list(self._bm25.get_scores(q_tokens))
        else:
            raw_scores = self._fallback_scores(q_tokens)

        max_score = max(raw_scores) if raw_scores else 0.0
        candidates: List[Tuple[int, float]] = []
        for idx, (rec, sc) in enumerate(zip(self._records, raw_scores)):
            if sc <= 0:
                continue
            meta = rec["meta"]
            if department and department != "All" and meta.get("department") != department:
                continue
            if doc_ids and meta.get("doc_id") not in doc_ids:
                continue
            if tag and tag != "All":
                tags_raw = str(meta.get("tags", ""))
                tags_list = [t.strip().lower() for t in tags_raw.split(",") if t.strip()]
                if tag.lower() not in tags_list:
                    continue
            norm_score = float(sc / max_score) if max_score > 0 else 0.0
            candidates.append((idx, norm_score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        out: List[Tuple[Dict[str, Any], str, float]] = []
        for idx, score in candidates[:top_k]:
            rec = self._records[idx]
            out.append((rec["meta"], rec["text"], score))
        return out

    def delete_by_doc_id(self, doc_id: str) -> None:
        if not self._records:
            return
        keep_recs: List[Dict[str, Any]] = []
        keep_tokens: List[List[str]] = []
        for rec, toks in zip(self._records, self._tokenized_corpus):
            if rec["meta"].get("doc_id") != doc_id:
                keep_recs.append(rec)
                keep_tokens.append(toks)
        if len(keep_recs) == len(self._records):
            return
        self._records = keep_recs
        self._tokenized_corpus = keep_tokens
        self._rebuild_model()
        self._save()

    def count(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records = []
        self._tokenized_corpus = []
        self._bm25 = None
        if self.persist_path.exists():
            self.persist_path.unlink(missing_ok=True)
