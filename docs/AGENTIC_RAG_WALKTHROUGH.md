# Agentic RAG walkthrough

This note follows one document question through the LangGraph in `admin/rag_graph`. The goal is to show how `StateGraph`, shared state, hybrid retrieval, reranking, conditional edges, grading, and query rewrite fit together in this repository.

## Why a graph instead of a single function

The previous chat path retrieved once and generated. That is enough for a first question with obvious keywords. Follow-ups and weak first retrievals need extra steps: rewrite the query, search again, rerank the pool, and refuse to generate from irrelevant chunks. A `StateGraph` makes those steps and branches visible.

The compiled graph is built in `admin/rag_graph/graph.py`:

1. `contextualize_query`, which also splits a multi-part question into `sub_queries`
2. `retrieve` for every active sub-query
3. `rerank`
4. `grade_documents`, which accumulates evidence and checks coverage
5. `rewrite_query` when coverage is incomplete and hop budget remains
6. `generate`

`START` always enters `contextualize_query`. After retrieval the graph always runs `rerank` before grading. `generate` always goes to `END`.

## State

`admin/rag_graph/state.py` defines `RAGState` as a `TypedDict`. LangGraph merges each node's return value into that state. Nodes only return the keys they change.

Important fields:

- `question`: the redacted user question
- `standalone_query`: the string that retrieval actually embeds and scores
- `sub_queries`: one query for a single fact, or 2-4 focused queries for a multi-part question
- `conversation_history`: recent turns loaded from MongoDB or the in-memory fallback
- `retrieved_chunks` / `reranked_chunks` / `graded_chunks` / `relevant_chunks`
- `evidence_chunks`: relevant chunks kept across hops, deduplicated by document and chunk
- `rewrite_count` and `max_rewrites`
- `hop_count`, `max_hops`, `missing_aspects`, `follow_up_query`, and `pages_covered`
- `retrieval_mode`, `rerank_backend`, and `query_rewrite_backend`
- `trace`: node names in the order they ran
- `timings_ms` and `stage_timings`: wall time for each node, accumulated across rewrite loops

The FastAPI response copies those counters and timings into `graph_trace`. Existing fields (`answer`, `sources`, `session_id`, `conversation_id`) stay in place. The Angular trace panel reads `graph_trace` to show the node sequence, rewrite count, chunk funnel, standalone query, grounding flag, and milliseconds.

## contextualize_query

File: `admin/rag_graph/nodes.py`

This node reads conversation history and decides whether retrieval is needed. A follow-up such as "What are its exceptions?" is not a good search query by itself.

`QUERY_REWRITE_BACKEND=auto` asks the chat model for a standalone query when `LLM_BACKEND=bedrock` and AWS credentials exist. `QUERY_REWRITE_BACKEND=llm` forces that path. `rules`, extractive mode, missing credentials, and any model error all fall back to `services/query_context.py`, which prepends the previous user turn so pronouns such as "its" resolve before retrieval. Pytest and local offline runs stay on the rule path, so they do not need API keys.

The same node sets `needs_retrieval`. Small-talk turns such as "thanks" skip retrieval and go straight to `generate`. The conditional edge is `route_after_contextualize` in `admin/rag_graph/edges.py`.

It also decomposes the standalone query. `DECOMPOSE_BACKEND=auto` uses the chat model only when a Bedrock chat backend is available. Otherwise `services/query_decompose.py` splits on a second question, or on `and` / `versus` / `compared to` when both sides are substantial. A single-fact question stays one query, so an ordinary turn still does one search. The split is stored in `sub_queries`.

History comes from the existing conversation service. Production uses MongoDB Atlas. Tests set `MONGO_BACKEND=memory`.

## retrieve

The retrieve node embeds each active query and calls `retrieve_documents` with both the vector and the query text. On the first hop those queries are `sub_queries`. On a later hop the query is the follow-up reference, such as `Appendix C`.

Hits from every sub-query are merged by `(document_id, chunk_id)`, keeping the stronger fused score. If the document has a TOC file, section hits boost chunks whose page falls inside a matching heading. Documents ingested before the TOC index existed have no such file, and retrieval continues without that boost.

`MAX_CHUNKS_PER_PAGE` (default 2) and a lexical MMR pass then stop one dense page from filling `top_k`. That is what lets page 10, page 100, and page 500 survive together. The same cap runs again after rerank.

`RETRIEVAL_MODE` chooses the ranker:

- `hybrid` (default) takes a candidate pool from FAISS `IndexFlatIP` and a second pool from a pure-Python BM25 scorer, then fuses the two ranked lists with Reciprocal Rank Fusion. `RRF_K` defaults to 60. `RETRIEVAL_CANDIDATE_POOL` defaults to 20.
- `vector` keeps FAISS only.
- `bm25` keeps the keyword scorer only.

BM25 lives in `admin/services/hybrid_retrieval.py`. It does not download a search package, so Windows PowerShell and offline pytest can run it. Callers that omit `query_text` still get the original FAISS ranking.

Retrieval and ranking run on child chunks. `retrieve_documents` loads the stored chunk JSON, then searches the persisted per-document `IndexFlatIP` files under `FAISS_INDEX_DIR` with `search_persisted`. The first load writes a missing index, and a stale index is rebuilt when the stored chunk ids no longer match. Loaded indexes stay in process memory until `clear_document_cache(document_id)` or document delete removes the files. If a persisted index cannot be read, ranking falls back to building an in-memory index from the loaded vectors.

RRF scores are small fractions. The chunk `score` used by the grader and by citations stays the FAISS cosine (or the BM25 score in BM25-only mode). The fused value is stored separately as `rrf_score`, and the result order follows RRF.

Embeddings come from Bedrock Titan when `EMBEDDING_BACKEND=bedrock` or when `auto` finds AWS credentials. Otherwise the local hasher in `admin/services/embedding_service.py` is used. The hasher is deterministic, which is why pytest and the 100-question eval can run offline.

## rerank

`rerank` is an explicit node between `retrieve` and `grade_documents`, so it appears in `graph_trace.nodes`.

`RERANK_BACKEND` accepts `auto`, `cross_encoder`, `llm`, or `lexical`.

`cross_encoder` scores each `(query, chunk)` pair with `sentence-transformers`. The default model is `cross-encoder/ms-marco-MiniLM-L-6-v2`, and `CROSS_ENCODER_MODEL` can point at another model such as `BAAI/bge-reranker-base`. The model is loaded only when that backend is selected. Offline pytest does not download weights unless `CROSS_ENCODER_ALLOW_DOWNLOAD=1`. If the package or the cached weights are missing, or the model raises, rerank falls back to the LLM or lexical path.

`auto` uses a cross-encoder only when the package is installed and the weights are already cached, or when downloads are explicitly allowed. Otherwise it uses the chat model only when Bedrock is the configured LLM and AWS credentials exist. The lexical reranker is the offline default. That scorer combines query-token coverage, lexical overlap, an exact-phrase bonus, the retrieval score, and the fused RRF score. It writes `rerank_score` and leaves the original `score` in place so grading thresholds still apply.

`RERANK_BACKEND=llm` asks the model to return chunk ids, best first. Unknown ids are ignored. An empty or failed response falls back to the lexical reranker.

The node records `reranked_count`, the active `rerank_backend`, and its own timing. `graph_trace.rerank_backend` is the backend that actually scored the returned chunks.

## Section index at ingestion

PDF text is extracted with `pdfplumber` when that package is installed. Tables are appended as Markdown rows so a value stays on the same line as its column headers. If `pdfplumber` is missing or fails, extraction falls back to `pypdf`.

The default ingestion path then builds parent-child chunks. `PARENT_CHUNK_SIZE` defaults to 1400 characters. `CHILD_CHUNK_SIZE` defaults to 400, with `CHILD_CHUNK_OVERLAP` default 80. Each child stores `parent_id` and `parent_text`. The indexed child text starts with a contextual header of filename, section heading, and page number. `raw_text` keeps the clean child snippet for citations. Callers that pass an explicit `chunk_size` still use the older flat splitter, and those chunks also receive the contextual header. Legacy stored chunks without `parent_id` continue to retrieve and generate as before.

`process_pdf` looks for short heading lines such as `Appendix C`, `Section 4.2`, or `Schedule D`. `services/toc_index.py` turns those headings into a compact index: heading, page range, keywords, and a short summary. The index is stored at `toc/{document_id}.json` beside the chunk JSON. Each chunk also records `section_heading` in its metadata. CSV uploads do not build a TOC.

## grade_documents

Reranking still returns the best remaining chunks, even when they are a poor match. The grader marks each reranked chunk relevant or irrelevant. Newly relevant chunks are appended to `evidence_chunks` instead of replacing the previous hop.

When `GRADE_BACKEND=llm` and a chat model is available, the grader asks the model for YES or NO. Offline runs use a deterministic fallback: a chunk passes if its retrieval score is at least `GRADE_MIN_SCORE` (default 0.18) or its lexical overlap with the query is at least `GRADE_MIN_OVERLAP` (default 0.12). That fallback is what pytest uses, so the rewrite edge is exercised without API keys.

After grading, `services/coverage.py` checks whether the accumulated evidence covers every sub-query and whether a retrieved chunk points at another place, for example `see Appendix C`, `refer to Section 4.2`, `Schedule D`, or `page 500`. A pointer is unresolved until some other evidence chunk actually contains that appendix, section, or page.

`COVERAGE_BACKEND=llm` asks the chat model whether the evidence is sufficient and what follow-up query to run. Offline runs, missing credentials, and model errors use the lexical coverage check. The result is stored as `coverage_ok`, `missing_aspects`, `follow_up_query`, and `pages_covered`.

## decide_to_generate

This is the conditional edge after grading:

- If `coverage_ok` is true, go to `generate`.
- Else if `rewrite_count < max_rewrites` and `hop_count < max_hops`, go to `rewrite_query`.
- Else go to `generate` anyway. With no evidence, generate returns the existing no-match answer and does not call the chat model.

`MAX_RETRIEVAL_HOPS` defaults to the same value as `MAX_QUERY_REWRITES` (2).

`rewrite_query` increments `rewrite_count` and `hop_count`, then the graph edges back to `retrieve`. If the first hop already found evidence but a cross-reference is still missing, the next query is that reference. If the first hop found nothing useful, the node uses the same rewrite backends as before: an LLM rewrite when one is available, otherwise the rule rewriter. That is the multi-hop loop.

`tests/test_langgraph_rag.py` forces the first retrieval to return an irrelevant low-score chunk, then a relevant chunk on the second call. The assertion is that `rewrite_query` ran and `retrieve` ran twice. `tests/test_multipage_retrieval.py` covers the page cap, TOC extraction, a question whose facts sit on pages 10, 100, and 500, and a page-10 sentence that sends the second hop to Appendix C on page 500.

## generate

If evidence exists, generate sorts it by document and page, labels each source `[Page N]` and the section heading when one is known, and writes an answer. Citations are formatted from the matched child chunks, using `raw_text` when it is present, so the snippet stays tied to the filename, page, and child passage. Before the answer is written, `expand_parent_context` replaces each child with its parent text and keeps a shared parent only once. Flat chunks without `parent_id` pass through unchanged. The grounded prompt asks the model to synthesize across those pages and to reconcile a rule on one page with an exception on another. Citations are formatted in `admin/services/citation_service.py` with `document_id`, `filename`, `page`, `chunk_id`, `score`, and `snippet`. Those objects are returned as both `sources` (Angular) and `citations`.

A lightweight grounding check looks for token overlap between the answer and the graded chunks. It is a sanity flag in `graph_trace.grounding_ok`, not a RAGAS score.

When no LLM is configured, a single-page hit still returns the top chunk. When the evidence spans more than one page, the extractive answer lists each page's snippet under its `[Page N]` label. Production still uses Bedrock when credentials and `LLM_BACKEND` allow it.

## graph_trace timings

Each node adds its wall time to `timings_ms` and appends `{node, ms}` to `stage_timings`. If a rewrite loop runs `retrieve` twice, `timings_ms.retrieve` is the sum of both visits, while `stage_timings` keeps the individual visits in order. `total_latency_ms` is the sum of the node timings. `POST /chat` returns that object so the Angular inspector can show real node times, the rewrite count, retrieved / reranked / relevant counts, the standalone query, the sub-queries, hop count, pages covered, missing aspects, and TOC hits.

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
