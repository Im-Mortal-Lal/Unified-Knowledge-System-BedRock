"""Compile and run the Agentic RAG StateGraph.

Flow:
    START → contextualize_query
         → retrieve → rerank → grade_documents
         → generate                       if graded chunks pass
         → rewrite_query → retrieve       otherwise, up to max_rewrites
         → END
"""

from __future__ import annotations

import os

from langgraph.graph import END, START, StateGraph

from rag_graph.checkpointer import get_checkpointer
from rag_graph.edges import decide_to_generate, route_after_contextualize
from rag_graph.nodes import (
    contextualize_query,
    generate,
    grade_documents,
    rerank,
    retrieve,
    rewrite_query,
)
from rag_graph.state import RAGState


_compiled = None


def build_rag_graph(checkpointer=None):
    builder = StateGraph(RAGState)
    builder.add_node("contextualize_query", contextualize_query)
    builder.add_node("retrieve", retrieve)
    builder.add_node("rerank", rerank)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("generate", generate)

    builder.add_edge(START, "contextualize_query")
    builder.add_conditional_edges(
        "contextualize_query",
        route_after_contextualize,
        {"retrieve": "retrieve", "generate": "generate"},
    )
    builder.add_edge("retrieve", "rerank")
    builder.add_edge("rerank", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"generate": "generate", "rewrite_query": "rewrite_query"},
    )
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate", END)
    return builder.compile(checkpointer=checkpointer or get_checkpointer())


def get_rag_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_rag_graph()
    return _compiled


def reset_rag_graph() -> None:
    global _compiled
    _compiled = None


def run_rag_graph(
    question: str,
    document_ids: list[str],
    top_k: int = 5,
    conversation_history: list | None = None,
    thread_id: str | None = None,
    max_rewrites: int | None = None,
) -> dict:
    graph = get_rag_graph()
    thread_id = thread_id or "anonymous"
    initial: RAGState = {
        "question": question,
        "document_ids": document_ids,
        "top_k": top_k,
        "conversation_history": conversation_history or [],
        "thread_id": thread_id,
        "rewrite_count": 0,
        "max_rewrites": int(
            max_rewrites
            if max_rewrites is not None
            else os.getenv("MAX_QUERY_REWRITES", "2")
        ),
        "hop_count": 0,
        "max_hops": int(
            os.getenv(
                "MAX_RETRIEVAL_HOPS",
                str(
                    max_rewrites
                    if max_rewrites is not None
                    else os.getenv("MAX_QUERY_REWRITES", "2")
                ),
            )
        ),
        "evidence_chunks": [],
        "trace": [],
        "timings_ms": {},
        "stage_timings": [],
    }
    final_state = graph.invoke(
        initial,
        config={"configurable": {"thread_id": thread_id}},
    )
    sources = final_state.get("sources") or []
    timings = final_state.get("timings_ms") or {}
    total_latency_ms = round(sum(float(value) for value in timings.values()), 3)
    return {
        "answer": final_state.get("answer") or "",
        "sources": sources,
        "citations": final_state.get("citations") or sources,
        "graph_trace": {
            "nodes": final_state.get("trace") or [],
            "rewrite_count": int(final_state.get("rewrite_count") or 0),
            "hop_count": int(final_state.get("hop_count") or 0),
            "sub_queries": final_state.get("sub_queries") or [],
            "pages_covered": final_state.get("pages_covered") or [],
            "missing_aspects": final_state.get("missing_aspects") or [],
            "toc_hits": final_state.get("toc_hits") or [],
            "decompose_backend": final_state.get("decompose_backend"),
            "coverage_backend": final_state.get("coverage_backend"),
            "retrieved_count": int(final_state.get("retrieved_count") or 0),
            "reranked_count": int(final_state.get("reranked_count") or 0),
            "graded_count": int(final_state.get("graded_count") or 0),
            "relevant_count": int(final_state.get("relevant_count") or 0),
            "standalone_query": final_state.get("standalone_query") or question,
            "grounding_ok": bool(final_state.get("grounding_ok", True)),
            "thread_id": thread_id,
            "retrieval_mode": final_state.get("retrieval_mode"),
            "rerank_backend": final_state.get("rerank_backend"),
            "query_rewrite_backend": final_state.get("query_rewrite_backend"),
            "timings_ms": timings,
            "stage_timings": final_state.get("stage_timings") or [],
            "total_latency_ms": total_latency_ms,
        },
    }
