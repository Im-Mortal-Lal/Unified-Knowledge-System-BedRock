"""Shared state for the Agentic RAG StateGraph.

LangGraph copies this TypedDict between nodes. Each node returns a partial
update; omitted keys keep their previous values. Keeping the schema explicit
makes the rewrite loop easier to follow than a bag of untyped kwargs.
"""

from typing import Any, TypedDict


class RAGState(TypedDict, total=False):
    # Original user question, already privacy-redacted by the FastAPI route.
    question: str
    # Standalone search query after history contextualization or a rewrite.
    standalone_query: str
    conversation_history: list[dict[str, Any]]
    document_ids: list[str]
    top_k: int
    thread_id: str

    needs_retrieval: bool
    retrieved_chunks: list[dict[str, Any]]
    graded_chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]

    rewrite_count: int
    max_rewrites: int

    answer: str
    sources: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    grounding_ok: bool

    # Node names in execution order, plus counters the API returns as graph_trace.
    trace: list[str]
    retrieved_count: int
    graded_count: int
    relevant_count: int
