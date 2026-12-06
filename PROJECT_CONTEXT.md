# Provider-Agnostic Annual Report Knowledge Engine (RAG Chatbot)

## Objective

Build an audit-grade Q&A web application that answers questions from corporate Annual Report PDFs (100+ pages).

## Finalized Architecture

- Backend: Flask
- PDF extraction: PyMuPDF only (`import pymupdf`)
- Text chunking: Recursive Character Text Splitter
- Financial tables: Custom table-aware chunking
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Vector database: ChromaDB with persistent local storage
- Retrieval: Hybrid semantic and keyword retrieval
- LLM: Gemini initially, with provider adapters for OpenAI and Anthropic Claude
- Configuration: `.env`
- PDF processing: One-time ingestion with `ingest.py`; reuse persistent ChromaDB
- Frontend: HTML/CSS

## Strict Requirements

1. Never upload the raw PDF to any LLM API.
2. Extract all PDF content locally using PyMuPDF only.
3. Preserve financial table row-to-year relationships.
4. Every chunk must include page number, section, and content type metadata.
5. Every answer must cite actual source page numbers and exact source excerpts.
6. If information is missing or ambiguous, return exactly:
   `Information not found in the provided document`.
7. Use official SDKs for Gemini, OpenAI, and Anthropic.
8. Never expose API keys or commit `.env`.

## Environment

- Python 3.11.9
- Virtual environment: `.venv`
- Dependencies: installed successfully
- Gemini API: configured and successfully tested with `test_gemini.py`
- PDF location: `data/annual_report.pdf`
- ChromaDB storage: `chroma_db/`

## Project Structure

- `app.py`
- `ingest.py`
- `config.py`
- `requirements.txt`
- `.env.example`
- `.env`
- `.gitignore`
- `README.md`
- `data/`
- `chroma_db/`
- `app/__init__.py`
- `app/routes.py`
- `app/pdf_extractor.py`
- `app/chunker.py`
- `app/embeddings.py`
- `app/vector_store.py`
- `app/retriever.py`
- `app/llm/__init__.py`
- `app/llm/base.py`
- `app/llm/gemini.py`
- `app/llm/openai_provider.py`
- `app/llm/claude.py`
- `app/templates/index.html`
- `static/style.css`

## Current Progress

- Project structure and virtual environment created.
- Dependencies installed and imports verified.
- Gemini API configured and successfully tested with `test_gemini.py`.
- Annual report PDF placed at `data/annual_report.pdf`.
- PDF extraction implemented in `app/pdf_extractor.py` using PyMuPDF.

## Working Instructions

- Implement one module at a time.
- Do not modify unrelated files.
- Avoid unnecessary complexity and additional libraries.
- Explain important decisions briefly.
- After each implementation, provide a summary and test command.
- Wait for test output before proceeding to the next module.

## Next Task

Implement `app/pdf_extractor.py` using PyMuPDF only.

The module must extract page-level text and tables, preserve table rows, page numbers, section headings when identifiable, and bounding boxes. It must not implement chunking, embeddings, retrieval, or LLM calls.
