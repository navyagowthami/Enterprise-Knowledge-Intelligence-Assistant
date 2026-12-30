# Enterprise Knowledge Intelligence Assistant (RAG)

A production-structured, **fully local** Retrieval-Augmented Generation (RAG) application built in Python with **hybrid search (Vector + BM25 + RRF Reranking)**, inline citation grounding, SHA-256 deduplication, usage analytics, automated RAG evaluation, and a modern **Streamlit multipage interface**.

Runs **100% locally with zero API keys required** out of the box, and optionally upgrades to **Ollama**, **OpenAI** (or any OpenAI-compatible API), **Google Gemini**, or **Anthropic Claude** via `.env` or the Settings page.

## Key Features

- **Multi-Format Enterprise Ingestion:** PDF, DOCX (paragraphs + tables), Markdown, TXT, CSV, and JSON with structure-aware recursive chunking, section heading tracking, overlap, and SHA-256 duplicate detection.
- **Hybrid Retrieval + RRF Reranking:** Combines dense semantic search (**ChromaDB** with automatic **NumPy** local fallback) and sparse lexical search (**BM25Okapi**), fused with weighted **Reciprocal Rank Fusion (RRF)** and a contextual reranker (term coverage, phrase match, header match, dual-signal bonus).
- **Zero-API Local Embeddings & Synthesis:**
  - Embeddings: `fastembed` (`BAAI/bge-small-en-v1.5`, lightweight ONNX — no PyTorch needed) → `sentence-transformers` → `ollama` → built-in offline `tfidf` fallback.
  - Generation: Built-in **Local Grounded Extractive Synthesizer** with inline `[1]`/`[2]` citations by default, plus one-click switching to **Ollama**, **OpenAI**, **Gemini**, or **Anthropic**.
- **Metadata & Filtering:** Department, document, and tag scoping across Chat and Retrieval Explorer.
- **SQLite Telemetry & Feedback:** Persistent document registry, query latency logs, confidence/grounding rates, thumbs-up/down feedback, and knowledge-gap tracking.
- **Automated RAG Evaluation Suite:** Built-in 10-question golden benchmark measuring **Recall@K**, **MRR**, **Keyword Coverage**, **Grounding Rate**, and **Latency**, with run history persisted to SQLite.
- **Built-in Enterprise Sample Documents:** Ready-to-load HR Leave & Benefits Policy, IT Security & Access SOP, Engineering Incident Playbook, and Q4 2025 Product Roadmap.

## Project Structure

```text
Enterprise Knowledge Intelligence Assistant/
├── app.py                              # Home dashboard & architecture overview
├── pages/
│   ├── 1_Chat_Assistant.py             # Grounded Q&A chat with inline citations & feedback
│   ├── 2_Knowledge_Base.py             # Multi-file upload, dedup, chunk inspector, re-index
│   ├── 3_Document_Explorer.py          # Vector vs BM25 vs Hybrid RRF side-by-side debugger
│   ├── 4_Analytics_and_Eval.py         # Plotly telemetry dashboard & Recall@K / MRR benchmark
│   └── 5_Settings.py                   # Runtime tuning, Ollama/API checks, JSON export & reset
├── src/
│   ├── config.py                       # Env-based settings & safe defaults
│   ├── models.py                       # Dataclasses for docs, chunks, citations, eval reports
│   ├── ingestion/
│   │   ├── loaders.py                  # PDF, DOCX, TXT, MD, CSV, JSON loaders
│   │   ├── chunker.py                  # Section-aware recursive chunker with overlap
│   │   └── pipeline.py                 # Deduplication, storage & indexing orchestrator
│   ├── retrieval/
│   │   ├── embeddings.py               # FastEmbed, SentenceTransformers, Ollama, TF-IDF
│   │   ├── vector_store.py             # ChromaDB + persistent Local NumPy fallback
│   │   ├── bm25_index.py               # Persistent BM25Okapi lexical index
│   │   ├── reranker.py                 # Weighted RRF + contextual reranker
│   │   └── retriever.py                # Unified HybridRetriever
│   ├── generation/
│   │   ├── prompts.py                  # Citation-grounded enterprise system prompts
│   │   ├── providers.py                # Extractive local, Ollama, OpenAI, Gemini, Anthropic
│   │   └── engine.py                   # RAG orchestrator, confidence & grounding verification
│   ├── storage/
│   │   └── metadata_db.py              # SQLite registry, query logs, feedback & eval history
│   ├── evaluation/
│   │   ├── dataset.py                  # 10 golden QA benchmark questions
│   │   └── metrics.py                  # Recall@K, MRR, keyword coverage & grounding suite
│   └── ui/
│       └── styles.py                   # Cached backend container & Streamlit theme
├── data/
│   ├── sample_docs/                    # 4 built-in enterprise sample documents
│   └── demo_enterprise_files/          # Extra mock files (PDF/DOCX/CSV/JSON/MD/TXT) for upload & dedup testing
├── tests/                              # Unit & integration test suite (pytest)
├── requirements.txt
└── .env.example
```

---

## Quick Start (macOS / zsh)

```bash
cd "/Users/jnavyagowthami/Enterprise Knowledge Intelligence Assistant"

# 1. (Optional) Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (skip if already installed in your active Python 3.13 environment)
pip install -r requirements.txt

# 3. (Optional) Copy environment config to enable Ollama / OpenAI / Gemini / Anthropic
cp .env.example .env

# 4. Run tests
pytest -v

# 5. Launch the Streamlit app
streamlit run app.py
```

> **Note for this laptop:** All required dependencies are already installed in global `python3` (`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`), so you can jump straight to `pytest -v` and `streamlit run app.py` without activating the empty `.venv`. If you prefer an isolated `.venv`, activate it first and run `pip install -r requirements.txt`.

Once the app opens in your browser (`http://localhost:8501`):

1. Click **Load Enterprise Sample Documents** on the Home page to load the 4 built-in documents (aligned with the evaluation benchmark).
2. Open **Knowledge Base → Upload & Ingest** and upload the extra mock enterprise files from `data/demo_enterprise_files/` (covers **PDF, DOCX, CSV, JSON, MD, and TXT**). To test **SHA-256 duplicate detection**, upload `data/demo_enterprise_files/duplicate_test/finance_expense_policy_COPY_for_dedup_test.pdf` after uploading `finance_expense_and_travel_policy.pdf`.
3. Ask questions in **Chat Assistant** and expand **Sources & Evidence** to verify inline citations.
4. Compare **Vector vs BM25 vs Hybrid RRF** scores in **Document Explorer**.
5. Run the golden benchmark in **Analytics & Eval** to inspect Recall@K, MRR, and keyword coverage.

---

## Enabling a Local or Cloud LLM (Optional)

By default, `LLM_PROVIDER=extractive` produces crisp, citation-grounded answers 100% locally with no LLM download or API key.

To upgrade to natural-language generative synthesis, edit `.env`:

- **Ollama (Free & Local):**
  ```env
  LLM_PROVIDER=ollama
  OLLAMA_BASE_URL=http://localhost:11434
  OLLAMA_MODEL=llama3.2
  ```
- **OpenAI (or compatible server like Groq / LM Studio / vLLM):**
  ```env
  LLM_PROVIDER=openai
  OPENAI_API_KEY=sk-...
  OPENAI_MODEL=gpt-4o-mini
  ```
- **Google Gemini:**
  ```env
  LLM_PROVIDER=gemini
  GEMINI_API_KEY=AIza...
  GEMINI_MODEL=gemini-2.0-flash
  ```
- **Anthropic Claude:**
  ```env
  LLM_PROVIDER=anthropic
  ANTHROPIC_API_KEY=sk-ant-...
  ANTHROPIC_MODEL=claude-3-5-sonnet-latest
  ```

If an external LLM is unavailable or errors out, the engine automatically falls back to local extractive synthesis and displays a clear warning badge.
