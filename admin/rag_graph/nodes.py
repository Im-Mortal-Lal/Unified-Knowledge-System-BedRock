"""LangGraph nodes for contextualize → retrieve → grade → rewrite → generate.

Each node is intentionally short. The comments explain why the step exists in
an Agentic RAG loop, not just what the code does.
"""

from __future__ import annotations

import os
import time

from rag_graph.state import RAGState
from services.citation_service import format_citations
from services.grading import grade_chunks, relevant_chunks
from services.privacy_service import redact_sensitive_data
from services.query_context import (
    contextualize_question,
    rewrite_search_query,
    should_retrieve,
)


def _append_trace(state: RAGState, node_name: str) -> list[str]:
    trace = list(state.get("trace") or [])
    trace.append(node_name)
    return trace


def _chat_service():
    # Late import so existing tests can patch chat_service.embeddings / llm /
    # retrieve_documents without the graph capturing the original functions.
    from services import chat_service

    return chat_service


def contextualize_query(state: RAGState) -> dict:
    """Resolve follow-ups against chat history before any vector search.

    Retrieval embeds `standalone_query`, not the raw follow-up, so "what are
    its exceptions?" can still hit the policy document named in the prior turn.
    """
    question = redact_sensitive_data((state.get("question") or "").strip())
    history = state.get("conversation_history") or []
    document_ids = state.get("document_ids") or []
    standalone = redact_sensitive_data(contextualize_question(question, history))
    return {
        "question": question,
        "standalone_query": standalone,
        "needs_retrieval": should_retrieve(question, document_ids),
        "rewrite_count": int(state.get("rewrite_count") or 0),
        "max_rewrites": int(state.get("max_rewrites") or os.getenv("MAX_QUERY_REWRITES", "2")),
        "trace": _append_trace(state, "contextualize_query"),
    }


def retrieve(state: RAGState) -> dict:
    """Embed the standalone query and run FAISS top-k search."""
    chat_service = _chat_service()
    query = redact_sensitive_data(state.get("standalone_query") or state.get("question") or "")
    started = time.perf_counter()
    query_embedding = chat_service.embeddings.embed_query(query)
    results = chat_service.retrieve_documents(
        query_embedding=query_embedding,
        document_ids=state.get("document_ids") or [],
        top_k=int(state.get("top_k") or 5),
    )
    chat_service.logger.info(
        "FAISS retrieval completed (chunks=%d, seconds=%.3f)",
        len(results),
        time.perf_counter() - started,
    )
    return {
        "retrieved_chunks": results,
        "retrieved_count": len(results),
        "trace": _append_trace(state, "retrieve"),
    }


def grade_documents(state: RAGState) -> dict:
    """Drop chunks that are a poor match so generation is not grounded on noise."""
    chat_service = _chat_service()
    query = state.get("standalone_query") or state.get("question") or ""
    graded = grade_chunks(query, state.get("retrieved_chunks") or [], llm=chat_service.llm)
    kept = relevant_chunks(graded)
    return {
        "graded_chunks": graded,
        "relevant_chunks": kept,
        "graded_count": len(graded),
        "relevant_count": len(kept),
        "trace": _append_trace(state, "grade_documents"),
    }


def rewrite_query(state: RAGState) -> dict:
    """Broaden the search query after a failed grade, then loop back to retrieve."""
    rewrite_count = int(state.get("rewrite_count") or 0) + 1
    rewritten = rewrite_search_query(
        original_question=state.get("question") or "",
        current_query=state.get("standalone_query") or "",
        history=state.get("conversation_history") or [],
        rewrite_count=rewrite_count,
    )
    return {
        "standalone_query": redact_sensitive_data(rewritten),
        "rewrite_count": rewrite_count,
        "trace": _append_trace(state, "rewrite_query"),
    }


def generate(state: RAGState) -> dict:
    """Write a grounded answer and attach structured citations."""
    chat_service = _chat_service()
    question = state.get("question") or ""
    history = state.get("conversation_history") or []
    chunks = state.get("relevant_chunks") or []

    if state.get("needs_retrieval") and not chunks:
        return {
            "answer": (
                "I couldn't find relevant information "
                "in the selected documents."
            ),
            "sources": [],
            "citations": [],
            "grounding_ok": True,
            "trace": _append_trace(state, "generate"),
        }

    if not state.get("needs_retrieval"):
        result = chat_service.generate_general_answer(question, history)
        return {
            "answer": result["answer"],
            "sources": [],
            "citations": [],
            "grounding_ok": True,
            "trace": _append_trace(state, "generate"),
        }

    citations = format_citations(chunks)
    answer = chat_service.generate_grounded_answer(question, chunks, history)
    grounding_ok = chat_service.lightweight_grounding_check(answer, chunks)
    return {
        "answer": answer,
        "sources": citations,
        "citations": citations,
        "grounding_ok": grounding_ok,
        "trace": _append_trace(state, "generate"),
    }
