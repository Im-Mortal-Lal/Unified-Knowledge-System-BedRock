# Document AI – Unified Knowledge System (RAG)

Tech stack: Python, FastAPI, LangGraph, FAISS, Amazon S3, MongoDB Atlas, AWS Bedrock / LLM APIs, Angular frontend, pytest

This repository is the backend and clients for a document question-answering system. You upload PDFs or employee CSVs, the service chunks and indexes them, and chat answers are grounded in retrieved passages with source citations.

The chat path is an explicit LangGraph `StateGraph`. Follow-up questions are rewritten from conversation history, FAISS retrieves candidate chunks, a grader keeps or rejects them, and a rewrite loop can run before generation. The older FastAPI routes, S3 object layout, MongoDB conversation schema, and Angular response fields are unchanged.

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
    R --> FAISS[FAISS IndexFlatIP]
    FAISS --> Grade[grade_documents]
    Grade -->|relevant chunks| G
    Grade -->|no relevant chunks and rewrites left| W[rewrite_query]
    W --> R
    Grade -->|rewrite budget exhausted| G
    G --> Cite[answer plus citations]
    Cite --> API
    Upload[PDF or CSV upload] --> Parse[page-aware parse and chunk]
    Parse --> Embed[Bedrock Titan or local hashing embeddings]
    Embed --> S3[S3 or local object store]
    Embed --> FAISS
```

Ingestion still writes the original file and chunk JSON to S3. Retrieval loads those chunks, persists a per-document FAISS index under `data/faiss`, and ranks with inner product over L2-normalized vectors. If AWS credentials are missing, embeddings fall back to a deterministic local hasher so indexing, tests, and the offline eval can run without paid keys.

## Measured results

These numbers come from `python -m eval.run_eval` on this repository's sample corpus. The runner indexed five generated PDFs through the same parse, chunk, embed, and FAISS path used by the API, then scored 100 questions. Embeddings were the local hashing fallback. Retrieval latency is query embedding plus FAISS search only.

| Metric | Result | Status |
| --- | --- | --- |
| Recall@5 | 0.95 (95/100) | measured |
| Recall@3 | 0.90 (90/100) | measured |
| Retrieval latency p50 | 0.483 ms | measured |
| Retrieval latency p95 | 0.592 ms | measured |
| RAGAS answer faithfulness | — | not yet measured; requires LLM API credentials |
| End-to-end LLM answer latency | — | not yet measured; requires LLM API credentials |

The raw JSON is in `results/retrieval_eval.json` and `results/retrieval_eval_summary.json`. Do not treat the retrieval latency as chat latency: generation, HTTP, and MongoDB writes were not part of that timer.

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

`pytest` covers PDF page metadata and chunking, FAISS ranking, citation formatting, history contextualization, the LangGraph rewrite loop, FastAPI chat with local storage and in-memory MongoDB, and the 100-question harness.

`python -m eval.run_eval` rebuilds `eval/sample_docs` if needed, scores Recall@3 and Recall@5, records p50/p95 retrieval latency, and writes `results/`. Faithfulness stays unmeasured unless a later run actually calls an LLM judge.

## Learning the graph

Read `docs/AGENTIC_RAG_WALKTHROUGH.md` for the state transitions, conditional edges, grader fallback, and rewrite loop. `docs/ARCHITECTURE.md` and `docs/EVALUATION.md` describe the same code paths without repeating the walkthrough.
