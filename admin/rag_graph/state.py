"""Shared state for the Agentic RAG StateGraph.

LangGraph copies this TypedDict between nodes. Each node returns a partial
update; omitted keys keep their previous values.
"""

from typing import Any, TypedDict


class RAGState(TypedDict, total=False):
    question: str
    standalone_query: str
    conversation_history: list[dict[str, Any]]
    document_ids: list[str]
    top_k: int
    thread_id: str

    needs_retrieval: bool
    retrieved_chunks: list[dict[str, Any]]
    reranked_chunks: list[dict[str, Any]]
    graded_chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]

    rewrite_count: int
    max_rewrites: int
    query_rewrite_backend: str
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
