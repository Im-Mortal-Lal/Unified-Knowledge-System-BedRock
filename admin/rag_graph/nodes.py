"""LangGraph nodes for contextualize → retrieve → rerank → grade → rewrite → generate.

Each node records its own wall time so `graph_trace.timings_ms` can show the
pipeline in the Angular inspector. Query rewrite uses an LLM when one is
configured and falls back to the rule rewriter on any error or offline run.
"""

from __future__ import annotations

import os
import time

from rag_graph.state import RAGState
from services.citation_service import format_citations
from services.grading import grade_chunks, relevant_chunks
from services.hybrid_retrieval import resolve_retrieval_mode
from services.privacy_service import redact_sensitive_data
from services.query_context import (
    contextualize_with_backend,
    rewrite_with_backend,
    should_retrieve,
)
from services.rerank import rerank_chunks, resolve_rerank_backend


def _append_trace(state: RAGState, node_name: str) -> list[str]:
    trace = list(state.get("trace") or [])
    trace.append(node_name)
    return trace


def _with_timing(state: RAGState, node_name: str, started: float, updates: dict) -> dict:
    elapsed = round((time.perf_counter() - started) * 1000, 3)
    timings = dict(state.get("timings_ms") or {})
    timings[node_name] = round(float(timings.get(node_name) or 0.0) + elapsed, 3)
    stages = list(state.get("stage_timings") or [])
    stages.append({"node": node_name, "ms": elapsed})
    updates["trace"] = _append_trace(state, node_name)
    updates["timings_ms"] = timings
    updates["stage_timings"] = stages
    return updates


def _chat_service():
    # Late import so tests can patch chat_service.embeddings, llm, and
    # retrieve_documents after the graph module has been imported.
    from services import chat_service

    return chat_service


def contextualize_query(state: RAGState) -> dict:
    """Resolve follow-ups before retrieval.

    The rule rewriter is always available. When QUERY_REWRITE_BACKEND resolves
    to llm, the node asks the chat model for a standalone query and keeps the
    rule result if that call fails.
    """
    started = time.perf_counter()
    chat_service = _chat_service()
    question = redact_sensitive_data((state.get("question") or "").strip())
    history = state.get("conversation_history") or []
    document_ids = state.get("document_ids") or []
    standalone, backend = contextualize_with_backend(question, history, llm=chat_service.llm)
    return _with_timing(
        state,
        "contextualize_query",
        started,
        {
            "question": question,
            "standalone_query": redact_sensitive_data(standalone),
            "needs_retrieval": should_retrieve(question, document_ids),
            "rewrite_count": int(state.get("rewrite_count") or 0),
            "max_rewrites": int(state.get("max_rewrites") or os.getenv("MAX_QUERY_REWRITES", "2")),
            "query_rewrite_backend": backend,
            "retrieval_mode": resolve_retrieval_mode(),
        },
    )


def retrieve(state: RAGState) -> dict:
    """Embed the standalone query and run hybrid, vector, or BM25 search."""
    started = time.perf_counter()
    chat_service = _chat_service()
    query = redact_sensitive_data(state.get("standalone_query") or state.get("question") or "")
    query_embedding = chat_service.embeddings.embed_query(query)
    results = chat_service.retrieve_documents(
        query_embedding=query_embedding,
        document_ids=state.get("document_ids") or [],
        top_k=int(state.get("top_k") or 5),
        query_text=query,
    )
    return _with_timing(
        state,
        "retrieve",
        started,
        {
            "retrieved_chunks": results,
            "retrieved_count": len(results),
            "retrieval_mode": resolve_retrieval_mode(),
        },
    )


def rerank(state: RAGState) -> dict:
    """Reorder the retrieved pool before the relevance grader sees it."""
    started = time.perf_counter()
    chat_service = _chat_service()
    query = state.get("standalone_query") or state.get("question") or ""
    chunks = state.get("retrieved_chunks") or []
    ranked = rerank_chunks(
        query,
        chunks,
        top_k=int(state.get("top_k") or 5),
        llm=chat_service.llm,
    )
    return _with_timing(
        state,
        "rerank",
        started,
        {
            "reranked_chunks": ranked,
            "reranked_count": len(ranked),
            "rerank_backend": resolve_rerank_backend(),
        },
    )


def grade_documents(state: RAGState) -> dict:
    """Keep chunks the reranker still considers useful for generation."""
    started = time.perf_counter()
    chat_service = _chat_service()
    query = state.get("standalone_query") or state.get("question") or ""
    pool = state.get("reranked_chunks")
    if pool is None:
        pool = state.get("retrieved_chunks") or []
    graded = grade_chunks(query, pool, llm=chat_service.llm)
    kept = relevant_chunks(graded)
    return _with_timing(
        state,
        "grade_documents",
        started,
        {
            "graded_chunks": graded,
            "relevant_chunks": kept,
            "graded_count": len(graded),
            "relevant_count": len(kept),
        },
    )


def rewrite_query(state: RAGState) -> dict:
    """Broaden the search after a failed grade, then loop back to retrieve."""
    started = time.perf_counter()
    chat_service = _chat_service()
    rewrite_count = int(state.get("rewrite_count") or 0) + 1
    rewritten, backend = rewrite_with_backend(
        original_question=state.get("question") or "",
        current_query=state.get("standalone_query") or "",
        history=state.get("conversation_history") or [],
        rewrite_count=rewrite_count,
        llm=chat_service.llm,
    )
    return _with_timing(
        state,
        "rewrite_query",
        started,
        {
            "standalone_query": redact_sensitive_data(rewritten),
            "rewrite_count": rewrite_count,
            "query_rewrite_backend": backend,
        },
    )


def generate(state: RAGState) -> dict:
    """Write a grounded answer and attach structured citations."""
    started = time.perf_counter()
    chat_service = _chat_service()
    question = state.get("question") or ""
    history = state.get("conversation_history") or []
    chunks = state.get("relevant_chunks") or []

    if state.get("needs_retrieval") and not chunks:
        return _with_timing(
            state,
            "generate",
            started,
            {
                "answer": (
                    "I couldn't find relevant information "
                    "in the selected documents."
                ),
                "sources": [],
                "citations": [],
                "grounding_ok": True,
            },
        )

    if not state.get("needs_retrieval"):
        result = chat_service.generate_general_answer(question, history)
        return _with_timing(
            state,
            "generate",
            started,
            {
                "answer": result["answer"],
                "sources": [],
                "citations": [],
                "grounding_ok": True,
            },
        )

    citations = format_citations(chunks)
    answer = chat_service.generate_grounded_answer(question, chunks, history)
    grounding_ok = chat_service.lightweight_grounding_check(answer, chunks)
    return _with_timing(
        state,
        "generate",
        started,
        {
            "answer": answer,
            "sources": citations,
            "citations": citations,
            "grounding_ok": grounding_ok,
        },
    )
