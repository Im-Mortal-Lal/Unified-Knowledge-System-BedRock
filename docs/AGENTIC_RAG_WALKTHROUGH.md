# Agentic RAG walkthrough

This note follows one document question through the LangGraph in `admin/rag_graph`. The goal is to show how `StateGraph`, shared state, hybrid retrieval, reranking, conditional edges, grading, and query rewrite fit together in this repository.

## Why a graph instead of a single function

The previous chat path retrieved once and generated. That is enough for a first question with obvious keywords. Follow-ups and weak first retrievals need extra steps: rewrite the query, search again, rerank the pool, and refuse to generate from irrelevant chunks. A `StateGraph` makes those steps and branches visible.

The compiled graph is built in `admin/rag_graph/graph.py`:

1. `contextualize_query`
2. `retrieve`
3. `rerank`
4. `grade_documents`
5. `rewrite_query` when grading fails and rewrite budget remains
6. `generate`

`START` always enters `contextualize_query`. After retrieval the graph always runs `rerank` before grading. `generate` always goes to `END`.

## State

`admin/rag_graph/state.py` defines `RAGState` as a `TypedDict`. LangGraph merges each node's return value into that state. Nodes only return the keys they change.

Important fields:

- `question`: the redacted user question
- `standalone_query`: the string that retrieval actually embeds and scores
- `conversation_history`: recent turns loaded from MongoDB or the in-memory fallback
- `retrieved_chunks` / `reranked_chunks` / `graded_chunks` / `relevant_chunks`
- `rewrite_count` and `max_rewrites`
- `retrieval_mode`, `rerank_backend`, and `query_rewrite_backend`
- `trace`: node names in the order they ran
- `timings_ms` and `stage_timings`: wall time for each node, accumulated across rewrite loops

The FastAPI response copies those counters and timings into `graph_trace`. Existing fields (`answer`, `sources`, `session_id`, `conversation_id`) stay in place. The Angular trace panel reads `graph_trace` to show the node sequence, rewrite count, chunk funnel, standalone query, grounding flag, and milliseconds.

## contextualize_query

File: `admin/rag_graph/nodes.py`

This node reads conversation history and decides whether retrieval is needed. A follow-up such as "What are its exceptions?" is not a good search query by itself.

`QUERY_REWRITE_BACKEND=auto` asks the chat model for a standalone query when `LLM_BACKEND=bedrock` and AWS credentials exist. `QUERY_REWRITE_BACKEND=llm` forces that path. `rules`, extractive mode, missing credentials, and any model error all fall back to `services/query_context.py`, which prepends the previous user turn so pronouns such as "its" resolve before retrieval. Pytest and local offline runs stay on the rule path, so they do not need API keys.

The same node sets `needs_retrieval`. Small-talk turns such as "thanks" skip retrieval and go straight to `generate`. The conditional edge is `route_after_contextualize` in `admin/rag_graph/edges.py`.

History comes from the existing conversation service. Production uses MongoDB Atlas. Tests set `MONGO_BACKEND=memory`.

## retrieve

The retrieve node embeds `standalone_query` and calls `retrieve_documents` with both the vector and the query text.

`RETRIEVAL_MODE` chooses the ranker:

- `hybrid` (default) takes a candidate pool from FAISS `IndexFlatIP` and a second pool from a pure-Python BM25 scorer, then fuses the two ranked lists with Reciprocal Rank Fusion. `RRF_K` defaults to 60. `RETRIEVAL_CANDIDATE_POOL` defaults to 20.
- `vector` keeps FAISS only.
- `bm25` keeps the keyword scorer only.

BM25 lives in `admin/services/hybrid_retrieval.py`. It does not download a search package, so Windows PowerShell and offline pytest can run it. Per-document FAISS indexes are still written under `FAISS_INDEX_DIR`. Callers that omit `query_text` still get the original FAISS ranking.

RRF scores are small fractions. The chunk `score` used by the grader and by citations stays the FAISS cosine (or the BM25 score in BM25-only mode). The fused value is stored separately as `rrf_score`, and the result order follows RRF.

Embeddings come from Bedrock Titan when `EMBEDDING_BACKEND=bedrock` or when `auto` finds AWS credentials. Otherwise the local hasher in `admin/services/embedding_service.py` is used. The hasher is deterministic, which is why pytest and the 100-question eval can run offline.

## rerank

`rerank` is an explicit node between `retrieve` and `grade_documents`, so it appears in `graph_trace.nodes`.

`RERANK_BACKEND=auto` uses the chat model only when Bedrock is the configured LLM and AWS credentials exist. Otherwise, and on any model error, `services/rerank.py` runs a deterministic lexical reranker. That scorer combines query-token coverage, lexical overlap, an exact-phrase bonus, the retrieval score, and the fused RRF score. It writes `rerank_score` and leaves the original `score` in place so grading thresholds still apply.

`RERANK_BACKEND=llm` asks the model to return chunk ids, best first. Unknown ids are ignored. An empty or failed response falls back to the lexical reranker.

The node records `reranked_count` and its own timing.

## grade_documents

Reranking still returns the best remaining chunks, even when they are a poor match. The grader marks each reranked chunk relevant or irrelevant.

When `GRADE_BACKEND=llm` and a chat model is available, the grader asks the model for YES or NO. Offline runs use a deterministic fallback: a chunk passes if its retrieval score is at least `GRADE_MIN_SCORE` (default 0.18) or its lexical overlap with the query is at least `GRADE_MIN_OVERLAP` (default 0.12). That fallback is what pytest uses, so the rewrite edge is exercised without API keys.

## decide_to_generate

This is the conditional edge after grading:

- If `relevant_chunks` is non-empty, go to `generate`.
- Else if `rewrite_count < max_rewrites` (default 2), go to `rewrite_query`.
- Else go to `generate` anyway. With no relevant chunks, generate returns the existing no-match answer and does not call the chat model.

`rewrite_query` increments `rewrite_count`, broadens `standalone_query`, and the graph edges back to `retrieve`. The same backend rules as contextualization apply: an LLM rewrite when one is available, otherwise the rule rewriter that appends the original question, the current query, and a short list of search cues. That is the Agentic RAG loop.

`tests/test_langgraph_rag.py` forces the first retrieval to return an irrelevant low-score chunk, then a relevant chunk on the second call. The assertion is that `rewrite_query` ran and `retrieve` ran twice. `tests/test_hybrid_rerank_rewrite.py` covers hybrid fusion, the lexical and mocked LLM rerankers, LLM query rewrite with a rules fallback, and `graph_trace` timings.

## generate

If relevant chunks exist, generate builds a document context, includes conversation history only for reference resolution, and writes an answer. Citations are formatted in `admin/services/citation_service.py` with `document_id`, `filename`, `page`, `chunk_id`, `score`, and `snippet`. Those objects are returned as both `sources` (Angular) and `citations`.

A lightweight grounding check looks for token overlap between the answer and the graded chunks. It is a sanity flag in `graph_trace.grounding_ok`, not a RAGAS score.

When no LLM is configured, generation falls back to an extractive answer taken from the top graded chunk. Production still uses Bedrock when credentials and `LLM_BACKEND` allow it.

## graph_trace timings

Each node adds its wall time to `timings_ms` and appends `{node, ms}` to `stage_timings`. If a rewrite loop runs `retrieve` twice, `timings_ms.retrieve` is the sum of both visits, while `stage_timings` keeps the individual visits in order. `total_latency_ms` is the sum of the node timings. `POST /chat` returns that object so the Angular inspector can show real node times, the rewrite count, retrieved / reranked / relevant counts, and the standalone query.

## Checkpointer and thread_id

`admin/rag_graph/checkpointer.py` compiles the graph with LangGraph `MemorySaver` by default. Set `LANGGRAPH_CHECKPOINT=sqlite` to persist checkpoints to `data/langgraph_checkpoints.sqlite`.

`/chat` passes the conversation id as `thread_id`. That checkpointer memory is separate from the MongoDB conversation document. MongoDB remains the user-visible history; the checkpointer is LangGraph's record of node state for that thread.

## What to read next

- `admin/rag_graph/graph.py` for the wiring
- `admin/rag_graph/nodes.py` for the six nodes
- `admin/services/hybrid_retrieval.py` and `admin/services/rerank.py` for search and rerank
- `admin/rag_graph/edges.py` for the two conditional branches
- `docs/ARCHITECTURE.md` for storage and API boundaries
- `docs/EVALUATION.md` for the measured retrieval numbers
