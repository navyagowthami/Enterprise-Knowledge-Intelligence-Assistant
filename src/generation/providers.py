"""Pluggable LLM providers with zero-dependency local extractive fallback."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import httpx

from src.config import AppConfig
from src.generation.prompts import ENTERPRISE_SYSTEM_PROMPT, build_user_prompt
from src.models import RetrievalResult
from src.retrieval.bm25_index import tokenize

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _clean_sentence(s: str) -> str:
    s = re.sub(r"^#{1,6}\s+", "", s.strip())
    s = re.sub(r"^[-*•]\s+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _sentence_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, len(a | b))


class BaseLLMProvider(ABC):
    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def generate(
        self,
        query: str,
        chunks: List[RetrievalResult],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Generate a cited answer from retrieved chunks."""


class ExtractiveLocalProvider(BaseLLMProvider):
    """100% local, zero-API grounded synthesizer that extracts & cites top facts."""

    provider_name = "extractive"
    model_name = "local-grounded-synthesizer"

    def generate(
        self,
        query: str,
        chunks: List[RetrievalResult],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        if not chunks:
            return (
                "I could not find sufficient information in the indexed knowledge base "
                "to answer this question."
            )

        q_tokens = set(tokenize(query))
        q_lower = query.lower()
        scored_sentences: List[Tuple[float, int, str, set[str], str]] = []

        for rank_idx, ch in enumerate(chunks, start=1):
            raw_parts = _SENTENCE_SPLIT_RE.split(ch.text)
            for part in raw_parts:
                sent = _clean_sentence(part)
                if len(sent) < 25:
                    continue
                # Skip pure table dividers or markdown artifacts
                if set(sent) <= {"-", "|", "=", ":", " "}:
                    continue
                s_tokens = set(tokenize(sent))
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
                # Reward exact numbers, SLAs, durations, percentages when answering factual queries
                has_concrete = 0.08 if re.search(r"\b\d+(\.\d+)?(%|h|hr|hrs|hour|hours|day|days|min|minutes|mo|months|k|m)?\b", sent.lower()) else 0.0
                exact_bonus = 0.15 if any(tok in sent.lower() for tok in q_tokens if len(tok) >= 4) else 0.0
                phrase_bonus = 0.2 if len(q_lower) > 6 and q_lower in sent.lower() else 0.0
                # Blend sentence match with parent chunk relevance
                total_score = (
                    0.50 * overlap
                    + 0.30 * ch.score
                    + has_concrete
                    + exact_bonus
                    + phrase_bonus
                    - (0.015 * (rank_idx - 1))
                )
                scored_sentences.append((total_score, rank_idx, sent, s_tokens, ch.doc_title))

        if not scored_sentences:
            top = chunks[0]
            snippet = top.text.strip()[:450]
            return f"Based on **{top.doc_title}** [1]:\n\n> {snippet}"

        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        selected: List[Tuple[int, str, str]] = []
        selected_token_sets: List[set[str]] = []
        max_points = 5

        for score, cite_idx, sent, s_tokens, doc_title in scored_sentences:
            # Skip near-duplicates
            if any(_sentence_similarity(s_tokens, prev) > 0.65 for prev in selected_token_sets):
                continue
            selected.append((cite_idx, sent, doc_title))
            selected_token_sets.append(s_tokens)
            if len(selected) >= max_points:
                break

        lead_idx, lead_sent, _ = selected[0]
        lines = [f"{lead_sent} [{lead_idx}]"]
        if len(selected) > 1:
            lines.append("")
            lines.append("**Key supporting details:**")
            for cite_idx, sent, _ in selected[1:]:
                lines.append(f"- {sent} [{cite_idx}]")

        return "\n".join(lines)


class OllamaProvider(BaseLLMProvider):
    """Local LLM inference via Ollama REST API."""

    provider_name = "ollama"

    def __init__(self, config: AppConfig) -> None:
        self.base_url = config.ollama_base_url.rstrip("/")
        self.model_name = config.ollama_model
        self.temperature = config.llm_temperature
        self.max_tokens = config.llm_max_tokens

    def generate(
        self,
        query: str,
        chunks: List[RetrievalResult],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        prompt = build_user_prompt(query, chunks, chat_history)
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ENTERPRISE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()


class OpenAIProvider(BaseLLMProvider):
    """OpenAI or OpenAI-compatible Chat Completions endpoint."""

    provider_name = "openai"

    def __init__(self, config: AppConfig) -> None:
        if not config.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not configured.")
        self.api_key = config.openai_api_key
        self.base_url = config.openai_base_url.rstrip("/")
        self.model_name = config.openai_model
        self.temperature = config.llm_temperature
        self.max_tokens = config.llm_max_tokens

    def generate(
        self,
        query: str,
        chunks: List[RetrievalResult],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        prompt = build_user_prompt(query, chunks, chat_history)
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": ENTERPRISE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()


class GeminiProvider(BaseLLMProvider):
    """Google Gemini REST API provider."""

    provider_name = "gemini"

    def __init__(self, config: AppConfig) -> None:
        if not config.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        self.api_key = config.gemini_api_key
        self.model_name = config.gemini_model
        self.temperature = config.llm_temperature
        self.max_tokens = config.llm_max_tokens

    def generate(
        self,
        query: str,
        chunks: List[RetrievalResult],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        prompt = build_user_prompt(query, chunks, chat_history)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": ENTERPRISE_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return "No response returned by Gemini."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(str(p.get("text", "")) for p in parts).strip()


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude Messages REST API provider."""

    provider_name = "anthropic"

    def __init__(self, config: AppConfig) -> None:
        if not config.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not configured.")
        self.api_key = config.anthropic_api_key
        self.model_name = config.anthropic_model
        self.temperature = config.llm_temperature
        self.max_tokens = config.llm_max_tokens

    def generate(
        self,
        query: str,
        chunks: List[RetrievalResult],
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        prompt = build_user_prompt(query, chunks, chat_history)
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": ENTERPRISE_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        blocks = data.get("content", [])
        return "".join(
            str(b.get("text", "")) for b in blocks if b.get("type") == "text"
        ).strip()


def create_llm_provider(config: AppConfig, override_provider: Optional[str] = None) -> BaseLLMProvider:
    name = (override_provider or config.llm_provider or "extractive").lower().strip()
    if name == "ollama":
        return OllamaProvider(config)
    if name == "openai":
        return OpenAIProvider(config)
    if name == "gemini":
        return GeminiProvider(config)
    if name == "anthropic":
        return AnthropicProvider(config)
    return ExtractiveLocalProvider()


def check_ollama_status(base_url: str) -> Tuple[bool, List[str], str]:
    """Ping local Ollama server and return (is_online, available_models, message)."""
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(f"{base_url.rstrip('/')}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
            return True, models, f"Connected to Ollama ({len(models)} model(s) installed)."
    except Exception as exc:
        return False, [], f"Ollama not reachable at {base_url}: {exc}"
