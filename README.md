# 📄 DocChat – RAG Chatbot

> Chat with your PDF and text documents using AI, entirely for free.

<!-- SCREENSHOT PLACEHOLDER
![DocChat screenshot](docs/screenshot.png)
-->

**Live demo:** _add your Streamlit Cloud URL here after deployment_

---

## Table of Contents
1. [Description](#description)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Tech Stack](#tech-stack)
5. [Quick Start](#quick-start)
6. [Get a Free Gemini API Key](#get-a-free-gemini-api-key)
7. [Deploy to Streamlit Community Cloud](#deploy-to-streamlit-community-cloud)
8. [Evaluation Results](#evaluation-results)
9. [Project Structure](#project-structure)
10. [Limitations](#limitations)
11. [Future Improvements](#future-improvements)

---

## Description

DocChat is a **production-quality Retrieval-Augmented Generation (RAG) chatbot** that lets you upload multiple PDF and text documents, then ask questions about them in a conversational interface. Every answer is grounded strictly in the uploaded documents, with source citations down to the page level.

The project is built entirely with free tools and is designed as a portfolio piece: clean code, full type hints, docstrings, tests, and an evaluation script that produces resume-ready metrics.

---

## Features

| # | Feature |
|---|---------|
| 1 | Upload multiple PDFs and `.txt` files; see page and chunk counts after indexing |
| 2 | Persistent ChromaDB vector store — survives app restarts |
| 3 | Duplicate detection — re-uploading the same file is a no-op |
| 4 | Multi-turn chat with history stored in session state |
| 5 | Follow-up question rewriting for accurate retrieval |
| 6 | Top-k retrieval with configurable relevance threshold |
| 7 | Strict grounding — the LLM cannot answer outside the documents |
| 8 | Per-answer source citations: file, page number, expandable excerpt |
| 9 | Streaming responses token-by-token |
| 10 | Sidebar controls: Clear Chat, Clear Documents, k slider, temperature slider |

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        A[User uploads PDF/TXT] --> B[rag/loader.py\nExtract text per page]
        B --> C[rag/chunker.py\nRecursiveCharacterTextSplitter\n800 chars · 100 overlap]
        C --> D[rag/vectorstore.py\nEmbed with all-MiniLM-L6-v2\nStore in ChromaDB]
    end

    subgraph Query
        E[User question] --> F[rag/chain.py\nRewrite for retrieval\nusing chat history]
        F --> G[rag/vectorstore.py\nSimilarity search\ntop-k chunks]
        G --> H{Context found?}
        H -- No --> I[Standard fallback reply]
        H -- Yes --> J[rag/chain.py\nBuild prompt with context]
        J --> K[Gemini 1.5 Flash\nStream answer]
        K --> L[app.py\nDisplay answer + sources]
    end

    D -.-> G
```

---

## Tech Stack

| Layer | Tool | Why |
|-------|------|-----|
| UI | [Streamlit](https://streamlit.io) | Rapid data-app UI, free cloud hosting |
| Pipeline | [LangChain](https://python.langchain.com) | Composable RAG abstractions |
| Vector DB | [ChromaDB](https://www.trychroma.com) | Local-first, no server needed |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | Fast, accurate, runs on CPU for free |
| LLM | [Gemini 1.5 Flash](https://ai.google.dev) | Free tier, 15 req/min, no credit card |
| PDF parsing | [pypdf](https://pypdf.readthedocs.io) | Pure-Python, lightweight |
| Config | python-dotenv | Keeps secrets out of code |

---

## Quick Start

### Prerequisites
- Python 3.10 or later
- A free Google Gemini API key (see below)

### 1 – Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/docchat.git
cd docchat
```

### 2 – Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3 – Install dependencies

```bash
pip install -r requirements.txt
```

> The first run downloads the `all-MiniLM-L6-v2` model (~90 MB). Subsequent runs use the local cache.

### 4 – Add your API key

```bash
cp .env.example .env
# Then open .env and replace the placeholder with your real key.
```

### 5 – (Optional) Generate the sample PDF

```bash
python data/create_sample_pdf.py
```

### 6 – Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### 7 – Run tests

```bash
pytest tests/ -v
```

### 8 – Run evaluation

```bash
python evaluate.py --pdf data/sample.pdf --k 4
```

Results are written to `evaluation_results.md`.

---

## Get a Free Gemini API Key

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Sign in with a Google account.
3. Click **Create API key** → **Create API key in new project**.
4. Copy the key and paste it into your `.env` file:
   ```
   GOOGLE_API_KEY=AIzaSy...
   ```

**Free-tier limits:** 15 requests per minute, 1 million tokens per day — more than enough for a portfolio demo.

---

## Deploy to Streamlit Community Cloud

1. Push your code to a public GitHub repository.  
   Make sure `.env` and `chroma_db/` are in `.gitignore` (they already are).

2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.

3. Connect your GitHub repository, set the main file to `app.py`.

4. Under **Advanced settings → Secrets**, add:
   ```toml
   GOOGLE_API_KEY = "AIzaSy..."
   ```

5. Click **Deploy**. The app installs dependencies from `requirements.txt` automatically.

> **Note on ChromaDB on Streamlit Cloud:** The vector store is written to the
> ephemeral container file system and is **reset on every redeploy or restart**.
> Users will need to re-upload documents. For a persistent deployment, replace
> ChromaDB with a hosted vector store (e.g. Pinecone free tier).

---

## Evaluation Results

Run `python evaluate.py` to regenerate. See [`evaluation_results.md`](evaluation_results.md) for the latest numbers.

| Metric | Value |
|--------|-------|
| Retrieval hit rate | _run evaluate.py to populate_ |
| Keyword match accuracy | _run evaluate.py to populate_ |
| Avg response time | _run evaluate.py to populate_ |

---

## Project Structure

```
docchat/
├── app.py                  # Streamlit UI (layout, session state, chat loop)
├── config.py               # All settings in one place
├── evaluate.py             # Offline evaluation script
├── requirements.txt        # Pinned dependencies
├── .env.example            # API key template
├── .gitignore
│
├── rag/
│   ├── __init__.py
│   ├── loader.py           # PDF + TXT → LangChain Documents
│   ├── chunker.py          # RecursiveCharacterTextSplitter
│   ├── vectorstore.py      # ChromaDB CRUD + similarity search
│   └── chain.py            # Gemini LLM, question rewriting, answer streaming
│
├── data/
│   ├── create_sample_pdf.py  # Generates sample.pdf
│   └── sample.pdf            # 5-page RAG overview (generated)
│
├── tests/
│   ├── __init__.py
│   ├── test_chunker.py     # Unit tests for chunking
│   ├── test_loader.py      # Unit tests for document loading
│   └── test_vectorstore.py # Integration tests with a fake embedding model
│
└── .streamlit/
    └── secrets.toml        # Streamlit Cloud secrets (not committed)
```

---

## Limitations

- **Scanned PDFs** (image-only): pypdf cannot extract text. Run [ocrmypdf](https://ocrmypdf.readthedocs.io) first.
- **Ephemeral vector store on Streamlit Cloud**: the ChromaDB folder is wiped on redeploy.
- **Free Gemini tier**: 15 requests/minute. Rapid successive questions will trigger a rate-limit error.
- **Language**: optimised for English; `all-MiniLM-L6-v2` supports other languages with degraded quality.
- **Tables and figures**: tabular data in PDFs may not extract correctly with pypdf.

---

## Future Improvements

- [ ] Hybrid search (dense + BM25 sparse) to handle vocabulary mismatches
- [ ] Cross-encoder re-ranking for more precise top-k selection
- [ ] Parent-document retrieval for wider context windows
- [ ] Persistent hosted vector store (Pinecone / Qdrant free tier)
- [ ] OCR fallback for scanned PDFs via ocrmypdf
- [ ] Table extraction with camelot or pdfplumber
- [ ] RAGAS evaluation for automated faithfulness and relevance scoring
- [ ] Docker Compose deployment option
- [ ] Multi-language support with multilingual-e5-large embeddings
