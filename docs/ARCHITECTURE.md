# Architecture

The system still has three runtime pieces: the Angular (or Streamlit) client, the FastAPI backend in `admin/`, and the stores behind that backend.

## Request path

`POST /chat` authenticates the caller, checks document ownership, loads conversation history, and calls `services.chat_service.generate_answer`. That function runs the LangGraph in `admin/rag_graph`.

Document questions take this route:

1. `contextualize_query` builds a standalone search string from the question and prior turns. It uses the chat model when `QUERY_REWRITE_BACKEND` resolves to `llm`, and the rule rewriter otherwise. Multi-part questions are also split into `sub_queries`.
2. `retrieve` searches each sub-query, fuses FAISS `IndexFlatIP` with BM25, boosts pages named by the document TOC when that index exists, and caps how many chunks one page may contribute.
3. `rerank` reorders the candidate pool. The LLM reranker runs only when configured and available; otherwise a lexical reranker is used.
4. `grade_documents` filters weak chunks and adds the kept chunks to `evidence_chunks`.
5. A coverage check looks for uncovered sub-queries and cross-references. `rewrite_query` may run, then retrieval repeats, up to `MAX_RETRIEVAL_HOPS`.
6. `generate` writes the answer from the accumulated pages and structured citations. `graph_trace` includes node timings, rewrite count, sub-queries, hop count, pages covered, and the retrieved / reranked / relevant counts.

General questions with document context turned off still use `generate_general_answer` and do not search FAISS.

## Ingestion

`POST /documents` accepts PDF and CSV. PDF pages are extracted with page numbers, split with configurable `CHUNK_SIZE` and `CHUNK_OVERLAP` (defaults 1000 and 200), redacted, embedded, and stored as chunk JSON. Headings are also written to a small TOC file at `toc/{document_id}.json`. Older documents without that file still retrieve normally. The original file is stored beside those chunks. A FAISS index is written per `document_id`.

S3 remains the production object store. `STORAGE_BACKEND=local` writes the same key layout under `LOCAL_STORAGE_DIR` for development and tests.

## Embeddings and retrieval

Production embeddings use Amazon Bedrock Titan when credentials are available. The local hashing embedder is the offline fallback.

Retrieval no longer ranks with a handwritten NumPy loop. Chunks are loaded into memory, then FAISS `IndexFlatIP` scores L2-normalized vectors. Hybrid mode also scores the same chunk text with BM25 and fuses the two lists. `RETRIEVAL_MODE`, `RRF_K`, and `RETRIEVAL_CANDIDATE_POOL` control that path. The display `score` stays a similarity-like value so grading thresholds remain meaningful; result order follows the fused rank. The `/chat` route still asks for top 8 chunks.

## Persistence

MongoDB Atlas stores users, document ownership, and conversation messages. If `MONGO_URI` is unset and `APP_ENV` is not production, the backend uses an in-memory Mongo-compatible store so local runs and tests can proceed.

LangGraph checkpoints are separate. They default to in-process `MemorySaver` keyed by conversation `thread_id`. SQLite is optional.

## Clients

The Angular app still posts `question`, `document_ids`, `use_documents`, and `session_id` to `/chat`. It still reads `answer`, `sources`, `session_id`, and `conversation_id`. Sources also carry `page` and `snippet`. The chat view shows those citations and a collapsible LangGraph trace from `graph_trace`, including node order, rewrite count, chunk counts, the standalone query, grounding, and timings. The document library supports drag-and-drop upload, progress, selection, metadata, refresh, and `DELETE /documents/{document_id}`.
