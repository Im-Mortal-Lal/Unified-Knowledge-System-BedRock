# Agentic RAG walkthrough

This note follows one document question through the LangGraph in `admin/rag_graph`. The goal is to show how `StateGraph`, shared state, conditional edges, grading, and query rewrite fit together in this repository.

## Why a graph instead of a single function

The previous chat path retrieved once and generated. That is enough for a first question with obvious keywords. Follow-ups and weak first retrievals need extra steps: rewrite the query, search again, and refuse to generate from irrelevant chunks. A `StateGraph` makes those steps and branches visible.

The compiled graph is built in `admin/rag_graph/graph.py`:

1. `contextualize_query`
2. `retrieve`
3. `grade_documents`
4. `rewrite_query` when grading fails and rewrite budget remains
5. `generate`

`START` always enters `contextualize_query`. `generate` always goes to `END`.

## State

`admin/rag_graph/state.py` defines `RAGState` as a `TypedDict`. LangGraph merges each node's return value into that state. Nodes only return the keys they change.

Important fields:

- `question`: the redacted user question
- `standalone_query`: the string that retrieval actually embeds
- `conversation_history`: recent turns loaded from MongoDB or the in-memory fallback
- `retrieved_chunks` / `graded_chunks` / `relevant_chunks`
- `rewrite_count` and `max_rewrites`
- `trace`: node names in the order they ran

The FastAPI response copies `trace` and the rewrite counters into `graph_trace`. Existing fields (`answer`, `sources`, `session_id`, `conversation_id`) stay in place.

## contextualize_query

File: `admin/rag_graph/nodes.py`

This node reads conversation history and decides whether retrieval is needed. A follow-up such as "What are its exceptions?" is not a good FAISS query by itself. `services/query_context.py` prepends the previous user turn so the standalone query still names the policy or topic.

The same node sets `needs_retrieval`. Small-talk turns such as "thanks" skip FAISS and go straight to `generate`. The conditional edge is `route_after_contextualize` in `admin/rag_graph/edges.py`.

History comes from the existing conversation service. Production uses MongoDB Atlas. Tests set `MONGO_BACKEND=memory`.

## retrieve

The retrieve node embeds `standalone_query` and calls `retrieve_documents`. That function loads chunk records from S3 or local storage, then ranks them with FAISS `IndexFlatIP`.

Embeddings come from Bedrock Titan when `EMBEDDING_BACKEND=bedrock` or when `auto` finds AWS credentials. Otherwise the local hasher in `admin/services/embedding_service.py` is used. The hasher is deterministic, which is why pytest and the 100-question eval can run offline.

FAISS indexes are also written per document under `FAISS_INDEX_DIR`. If a file is missing, retrieval rebuilds from the stored chunk JSON.

## grade_documents

Retrieval always returns the nearest chunks, even when they are a poor match. The grader marks each chunk relevant or irrelevant.

When `GRADE_BACKEND=llm` and a chat model is available, the grader asks the model for YES or NO. Offline runs use a deterministic fallback: a chunk passes if its FAISS score is at least `GRADE_MIN_SCORE` (default 0.18) or its lexical overlap with the query is at least `GRADE_MIN_OVERLAP` (default 0.12). That fallback is what pytest uses, so the rewrite edge is exercised without API keys.

## decide_to_generate

This is the conditional edge after grading:

- If `relevant_chunks` is non-empty, go to `generate`.
- Else if `rewrite_count < max_rewrites` (default 2), go to `rewrite_query`.
- Else go to `generate` anyway. With no relevant chunks, generate returns the existing no-match answer and does not call the chat model.

`rewrite_query` increments `rewrite_count`, broadens `standalone_query`, and the graph edges back to `retrieve`. That is the Agentic RAG loop.

`tests/test_langgraph_rag.py` forces the first retrieval to return an irrelevant low-score chunk, then a relevant chunk on the second call. The assertion is that `rewrite_query` ran and `retrieve` ran twice.

## generate

If relevant chunks exist, generate builds a document context, includes conversation history only for reference resolution, and writes an answer. Citations are formatted in `admin/services/citation_service.py` with `document_id`, `filename`, `page`, `chunk_id`, `score`, and `snippet`. Those objects are returned as both `sources` (Angular) and `citations`.

A lightweight grounding check looks for token overlap between the answer and the graded chunks. It is a sanity flag in `graph_trace.grounding_ok`, not a RAGAS score.

When no LLM is configured, generation falls back to an extractive answer taken from the top graded chunk. Production still uses Bedrock when credentials and `LLM_BACKEND` allow it.

## Checkpointer and thread_id

`admin/rag_graph/checkpointer.py` compiles the graph with LangGraph `MemorySaver` by default. Set `LANGGRAPH_CHECKPOINT=sqlite` to persist checkpoints to `data/langgraph_checkpoints.sqlite`.

`/chat` passes the conversation id as `thread_id`. That checkpointer memory is separate from the MongoDB conversation document. MongoDB remains the user-visible history; the checkpointer is LangGraph's record of node state for that thread.

## What to read next

- `admin/rag_graph/graph.py` for the wiring
- `admin/rag_graph/nodes.py` for the five nodes
- `admin/rag_graph/edges.py` for the two conditional branches
- `docs/ARCHITECTURE.md` for storage and API boundaries
- `docs/EVALUATION.md` for the measured retrieval numbers
