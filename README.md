# Document AI – Unified Knowledge System (RAG)

Tech stack: Python, FastAPI, LangGraph, FAISS, Amazon S3, MongoDB Atlas, AWS Bedrock / LLM APIs, Angular frontend, pytest

This repository is the backend and clients for a document question-answering system. You upload PDFs or employee CSVs, the service chunks and indexes them, and chat answers are grounded in retrieved passages with source citations.

The chat path is an explicit LangGraph `StateGraph`. Follow-up questions are rewritten from conversation history. A multi-part question is split into a few focused searches, hybrid search fuses FAISS and BM25, and a page cap keeps one dense page from crowding out later pages. A grader keeps relevant chunks, and a coverage check can send the graph back for a cross-reference such as an appendix on a distant page. The older FastAPI routes, S3 object layout, MongoDB conversation schema, and Angular response fields are unchanged. The Angular workspace also shows the graph trace, citations, and a document library with upload progress.

## Architecture

```mermaid
flowchart TD
    UI[Angular client] --> API[FastAPI /chat]
    API --> Auth[JWT session and document ownership]
    Auth --> History[MongoDB Atlas conversation history]
    History --> Graph[LangGraph StateGraph]
    Graph --> C[contextualize_query]
    C -->|needs retrieval| R[retrieve]
    C -->|small talk| G[generate]
    R --> Hybrid[FAISS IndexFlatIP plus BM25 RRF]
    Hybrid --> Rerank[rerank]
    Rerank --> Grade[grade_documents]
    Grade -->|evidence covers the question| G
    Grade -->|missing aspect or cross-reference and hops left| W[rewrite_query]
    W --> R
    Grade -->|hop budget exhausted| G
    G --> Cite[answer plus citations]
    Cite --> API
    Upload[PDF or CSV upload] --> Parse[page-aware parse and chunk]
    Parse --> Embed[Bedrock Titan or local hashing embeddings]
    Embed --> S3[S3 or local object store]
    Embed --> FAISS
```

Ingestion still writes the original file and chunk JSON to S3. PDF pages are read with table-aware extraction when `pdfplumber` is available, then split into parent and child chunks. Each child is indexed with a filename, heading, and page header. Retrieval loads those chunks, searches the persisted per-document FAISS index under `data/faiss`, and by default fuses FAISS inner-product ranks with a pure-Python BM25 rank using Reciprocal Rank Fusion. `RETRIEVAL_MODE` can switch that path to vector-only or BM25-only. The reranker then reorders the pool before grading. Generation expands a matched child to its parent text and cites the child snippet. If AWS credentials are missing, embeddings fall back to a deterministic local hasher, query rewrite falls back to rules, and reranking falls back to a lexical scorer, so indexing, tests, and the offline eval can run without paid keys. A cached cross-encoder is used only when `RERANK_BACKEND` selects it or `auto` finds the weights already on disk.

## Measured results

These numbers come from `python -m eval.run_eval` on this repository's sample corpus. The runner indexed five generated PDFs through the same parse, chunk, and embed path used by the API, then scored 100 questions with hybrid FAISS plus BM25 retrieval. Embeddings were the local hashing fallback. Retrieval latency is query embedding plus hybrid ranking only. The reranker and chat model are not part of this retrieval timer.

The before column is the baseline measured at `2026-12-19T15:53:40.983468+00:00`, before parent-child chunking. The after column is the run saved at `2026-12-19T16:01:25.900213+00:00`.

| Metric | Before | After | Status |
| --- | --- | --- | --- |
| Recall@5 | 0.97 (97/100) | 0.98 (98/100) | measured |
| Recall@3 | 0.95 (95/100) | 0.94 (94/100) | measured |
| MRR | 0.8929 | 0.9207 | measured |
| Retrieval latency p50 | 1.014 ms | 1.167 ms | measured |
| Retrieval latency p95 | 1.129 ms | 1.243 ms | measured |
| RAGAS answer faithfulness | — | — | not yet measured; requires LLM API credentials |
| End-to-end LLM answer latency | — | — | not yet measured; requires LLM API credentials |

The raw JSON is in `results/retrieval_eval.json` and `results/retrieval_eval_summary.json`. Do not treat the retrieval latency as chat latency: reranking, generation, HTTP, and MongoDB writes were not part of that timer. The same run also scored a separate 9-question harder split: Recall@5 0.6667 (6/9), MRR 0.6389. That split does not change the 100-question score.

A separate live Bedrock evaluation from an earlier 33-question run is still stored under `evaluation/`. That run used a different document set and is not the source of the table above.

## Repository layout

```
admin/                 FastAPI backend
admin/rag_graph/       LangGraph state, nodes, edges, checkpointer, compiled graph
admin/services/        PDF parsing, embeddings, FAISS, S3, MongoDB, grading, citations
frontend/              Angular client
User/                  Streamlit client
eval/                  100-question dataset, sample PDFs, eval runner
results/               Measured eval JSON
tests/                 pytest coverage for the graph, FAISS, citations, API, and eval
docs/                  Architecture, evaluation notes, LangGraph walkthrough
evaluation/            Earlier live Bedrock evaluation artifacts
```

## Local setup

Python 3.11+ is enough for the backend tests and the offline eval.

```bash
python -m pip install -r admin/requirements.txt
export PYTHONPATH=admin:.
export EMBEDDING_BACKEND=local
export LLM_BACKEND=extractive
export GRADE_BACKEND=lexical
export STORAGE_BACKEND=local
export MONGO_BACKEND=memory
export JWT_SECRET_KEY='replace-with-a-random-secret-of-at-least-32-bytes'
uvicorn app:app --app-dir admin --host 0.0.0.0 --port 8003
```

Copy `admin/.env.example` to `admin/.env` when you want Bedrock, S3, and MongoDB Atlas. Set `EMBEDDING_BACKEND=bedrock`, `LLM_BACKEND=bedrock`, `STORAGE_BACKEND=s3`, and a real `MONGO_URI` for that path.

Run the Angular client from `frontend/`:

```bash
npm install
npm start
```

The UI expects the API at `http://localhost:8003`.

## Docker

```bash
cp admin/.env.example admin/.env
# fill JWT_SECRET_KEY, MONGO_URI, BUCKET_NAME, and AWS settings
docker compose up --build
```

Compose starts MongoDB, the FastAPI container on port 8003, and the Streamlit user app on port 8502.

## Tests and evaluation

```bash
export PYTHONPATH=admin:.
pytest
python -m eval.run_eval
```

`pytest` covers PDF page metadata and chunking, FAISS and hybrid ranking, citation formatting, history contextualization, the rerank node, the LangGraph rewrite loop, FastAPI chat with local storage and in-memory MongoDB, and the 100-question harness.

`python -m eval.run_eval` rebuilds `eval/sample_docs` if needed, scores Recall@3, Recall@5, and MRR on the original 100 questions, records p50/p95 retrieval latency, and writes the harder split beside that score in `results/`. Faithfulness stays unmeasured unless a later run actually calls an LLM judge.

## Learning the graph

Read `docs/AGENTIC_RAG_WALKTHROUGH.md` for the state transitions, hybrid search, rerank node, conditional edges, grader fallback, rewrite loop, and `graph_trace` timings. `docs/ARCHITECTURE.md` and `docs/EVALUATION.md` describe the same code paths without repeating the walkthrough.
