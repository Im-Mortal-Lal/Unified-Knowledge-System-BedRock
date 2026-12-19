"""Shared state for the Agentic RAG StateGraph.

LangGraph copies this TypedDict between nodes. Each node returns a partial
update; omitted keys keep their previous values.
"""

from typing import Any, TypedDict


class RAGState(TypedDict, total=False):
    question: str
    standalone_query: str
    sub_queries: list[str]
    conversation_history: list[dict[str, Any]]
    document_ids: list[str]
    top_k: int
    thread_id: str

    needs_retrieval: bool
    retrieved_chunks: list[dict[str, Any]]
    reranked_chunks: list[dict[str, Any]]
    graded_chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]
    evidence_chunks: list[dict[str, Any]]

    rewrite_count: int
    max_rewrites: int
    hop_count: int
    max_hops: int
    coverage_ok: bool
    missing_aspects: list[str]
    follow_up_query: str
    pages_covered: list[int]
    toc_hits: list[dict[str, Any]]
    query_rewrite_backend: str
    decompose_backend: str
    coverage_backend: str
    retrieval_mode: str
    rerank_backend: str

    answer: str
    sources: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    grounding_ok: bool

    trace: list[str]
    timings_ms: dict[str, float]
    stage_timings: list[dict[str, Any]]
    retrieved_count: int
    reranked_count: int
    graded_count: int
    relevant_count: int
