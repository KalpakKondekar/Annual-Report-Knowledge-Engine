# Annual Report Knowledge Engine

## Overview

The Annual Report Knowledge Engine is a demonstration RAG application for
question answering over the TCS Integrated Annual Report 2024-25. It extracts
report text and financial tables locally, indexes the content, and returns
answers grounded in retrieved chunks with source page numbers and excerpts.

The original PDF is never sent to an LLM provider. Only retrieved text and
table chunks are included in answer-generation requests.

## Main features

- Local, page-level PDF extraction with PyMuPDF.
- Recursive text chunking and table-aware financial row chunking.
- Sentence Transformer embeddings and persistent local ChromaDB storage.
- Hybrid retrieval combining semantic similarity and local keyword matching.
- Gemini, OpenAI, and Anthropic provider adapters with Gemini as the default.
- Answers cite verified page metadata and include expandable source excerpts.
- Unsupported questions return exactly:
  `Information not found in the provided document`

## Architecture and RAG workflow

```mermaid
flowchart LR
    PDF["Annual report PDF<br/>local file"] --> Extract["PyMuPDF extraction<br/>page text and tables"]
    Extract --> Chunk["RCTS text chunking<br/>table-aware row chunking"]
    Chunk --> Embed["Sentence Transformers<br/>all-MiniLM-L6-v2"]
    Embed --> Store["Persistent local ChromaDB"]
    Store --> Retrieve["Hybrid retrieval<br/>semantic + keyword"]
    Retrieve --> LLM["Provider adapter<br/>Gemini / OpenAI / Anthropic"]
    LLM --> Answer["Answer with verified<br/>page citations and excerpts"]
    Answer --> UI["Flask HTML/CSS interface"]
```

Ingestion runs separately from Flask startup. The persistent ChromaDB collection
is reused for subsequent application runs.

## Technologies

| Area | Technology |
| --- | --- |
| Runtime | Python 3.11 |
| Web application | Flask |
| PDF extraction | PyMuPDF (`pymupdf`) |
| Text splitting | Recursive Character Text Splitter (`langchain-text-splitters`) |
| Embeddings | Sentence Transformers, `sentence-transformers/all-MiniLM-L6-v2` |
| Vector storage | ChromaDB persistent local collection |
| LLM providers | Official Google Gen AI, OpenAI, and Anthropic SDKs |
| Configuration | `python-dotenv` and `.env` |
| Frontend | HTML, CSS, and minimal JavaScript |

## Project structure

```text
Annual_Report_Knowledge_Engine/
|-- app.py                    # Flask entry point; no ingestion on startup
|-- config.py                 # Project paths and environment configuration
|-- ingest.py                 # One-time extraction, chunking, embedding, storage
|-- requirements.txt
|-- .env.example              # Safe configuration template
|-- .env                      # Local secrets; ignored by Git
|-- PROJECT_CONTEXT.md
|-- test_gemini.py            # Optional Gemini connectivity check
|-- app/
|   |-- __init__.py
|   |-- answer.py             # RAG answer and verified citation handling
|   |-- chunker.py
|   |-- embeddings.py
|   |-- pdf_extractor.py
|   |-- retriever.py
|   |-- routes.py
|   |-- vector_store.py
|   |-- llm/
|   |   |-- __init__.py      # Provider selection
|   |   |-- base.py
|   |   |-- gemini.py
|   |   |-- openai_provider.py
|   |   |-- claude.py
|   |-- templates/
|       |-- index.html
|-- static/
|   |-- style.css
|-- tests/
|   |-- test_chunker.py
|-- data/
|   |-- .gitkeep
|   |-- annual_report.pdf    # Local source; ignored by Git
|-- chroma_db/               # Persistent index; contents ignored by Git
|   |-- .gitkeep
|-- .venv/                   # Local virtual environment; ignored by Git
```

## Setup

From the project root, create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy the safe environment template and edit `.env`:

```powershell
Copy-Item .env.example .env
```

Set `LLM_PROVIDER` to `gemini` (default), `openai`, or `anthropic`, and set the
matching API key and model. The expected variables are:

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4o-mini
ANTHROPIC_API_KEY=your_anthropic_api_key
ANTHROPIC_MODEL=claude-sonnet-4-5
```

Only configure the provider you intend to use. Never commit `.env` or paste an
API key into source code. Restart the Python process after changing `.env`.
The annual report must be available locally at `data/annual_report.pdf`.

## Ingest the report

Run ingestion once after placing the PDF in `data/`:

```powershell
.\.venv\Scripts\python.exe ingest.py
```

The command reports progress, stores chunks and embeddings in `chroma_db/`,
and runs a sample Balance Sheet similarity check. Ingestion is not run when
Flask starts. Re-running ingestion for the same PDF skips existing chunk IDs.

## Start the Flask application

From the project root:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open <http://127.0.0.1:5000>. This built-in Flask server is for the assignment
demo, not production deployment.

## Example questions

- What is the value of property, plant and equipment in 2025?
- What is the consolidated balance sheet?
- What are the borrowings?
- What was the revenue from operations in 2025?

## Citation and source verification

The LLM is asked to return supporting retrieved chunk IDs, not page numbers.
Python checks those IDs against the retrieved chunks and obtains each citation
page from the chunk's stored `page_number` metadata. The UI displays the page
and exact retrieved chunk excerpt in an expandable source section. Invalid or
missing supporting IDs produce the exact not-found response above.

## Tests

Run the existing tests and a Python compilation check:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q app app.py config.py ingest.py test_gemini.py
```
