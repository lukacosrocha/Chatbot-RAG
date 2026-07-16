# CDQ 0301 RAG Chatbot

A local **Retrieval-Augmented Generation (RAG)** chatbot that answers questions about a
technical quality directive and its supporting documentation. Built as part of a
Master's thesis, it demonstrates a full, production-minded RAG pipeline running entirely
on a local machine: document ingestion, chunking, embeddings, vector search, source-aware
prompting, and an evaluation harness.

> **Note on scope & confidentiality**
> This repository contains **only the source code** of the system. The actual documents
> that were indexed, the built vector store, API keys, and internal thesis drafts are
> **intentionally excluded** (see [`.gitignore`](.gitignore)). To run it you provide your
> own documents and your own model credentials.

---

## Key features

- **End-to-end RAG pipeline** — scan → parse → chunk → embed → retrieve → generate.
- **Multi-format ingestion** — PDF, Excel (`.xlsx`/`.xlsm`), text and CSV parsers.
- **Source hierarchy awareness** — distinguishes *normative* sources from *supporting*
  material and constrains the answer accordingly (the model may not present support-only
  content as a binding requirement).
- **Query classification** — routes questions to the appropriate retrieval strategy.
- **Structured answers** — responses are split into clearly delimited blocks
  (answer / primary-source basis / support source) and cite every claim.
- **Multiple interfaces** — command line, a Streamlit web UI, and a desktop GUI
  (CustomTkinter).
- **Evaluation harness** — a question set with an automated runner and CSV export for
  measuring answer quality.
- **Pluggable providers** — works with a corporate Azure-OpenAI-compatible endpoint or
  the standard OpenAI API.

## Tech stack

| Area            | Technology                        |
| --------------- | --------------------------------- |
| Language        | Python 3.10+                      |
| LLM / Embeddings| OpenAI / Azure OpenAI-compatible  |
| Vector store    | ChromaDB                          |
| Parsing         | pypdf, openpyxl                   |
| Web UI          | Streamlit                         |
| Desktop UI      | CustomTkinter                     |
| Config          | python-dotenv                     |
| Logging         | loguru                            |
| Tests           | pytest                            |

## Architecture

```
Documents ──► Ingestion ──► Chunking ──► Embeddings ──► Vector store (Chroma)
                                                              │
User question ──► Query classifier ──► Retriever ────────────┘
                                          │
                                          ▼
                             Prompt builder (source hierarchy)
                                          │
                                          ▼
                                    LLM generation
                                          │
                                          ▼
                          Structured, cited response
```

## Project structure

```
main.py                     CLI entry point (ingest / evaluate / debug / ui / gui)
app/
  config.py                 Central configuration (env-driven)
  ingestion/                Folder scanning and ingestion pipeline
  parsers/                  PDF / Excel / text parsers
  chunking/                 Chunking + metadata
  retrieval/                Embeddings, vector store, retriever, query classifier
  generation/               Prompts, LLM client, response builder
  validation/               Governance / answer validation
  evaluation/               Evaluation runner and question set
  ui/                       Streamlit + desktop interfaces
  utils/                    Helpers
tests/                      Unit tests (pytest)
```

## Getting started

### 1. Prerequisites
- Python 3.10 or newer

### 2. Setup

```powershell
git clone <your-repo-url>
cd "Chatbot CDQ 0301"

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Configure

Copy the example environment file and fill in your own values:

```powershell
copy .env.example .env
```

Edit `.env` and set at least:
- `MODEL_PROVIDER` (`bosch_model_farm` or `openai`)
- your API key (`MODEL_FARM_API_KEY` **or** `OPENAI_API_KEY`)
- `SOURCE_FOLDER` — the folder with the documents you want to index
  (defaults to `./data/raw`)

### 4. Add documents & ingest

Place your `.pdf` / `.xlsx` / `.txt` / `.csv` files in `data/raw/` (or your
`SOURCE_FOLDER`) and build the vector store:

```powershell
python main.py --ingest
```

### 5. Run

```powershell
python main.py --gui        # desktop GUI
python main.py --ui         # Streamlit web UI
python main.py --debug "your question here"   # single question, full transparency
python main.py --evaluate   # run the evaluation set and export CSV
```

## Tests

```powershell
pytest
```

## License

This project is released for demonstration and educational purposes. See `LICENSE` if
present, or contact the author before reusing.
