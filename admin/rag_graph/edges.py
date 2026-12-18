"""Conditional edges for the Agentic RAG loop.

`decide_to_generate` is the classic self-RAG branch: generate when graded
chunks are relevant, otherwise rewrite and retrieve again until max_rewrites.
"""

from __future__ import annotations

from rag_graph.state import RAGState


def route_after_contextualize(state: RAGState) -> str:
    # Skip FAISS when the turn is small talk or no documents were selected.
    if state.get("needs_retrieval"):
        return "retrieve"
    return "generate"


def decide_to_generate(state: RAGState) -> str:
    if state.get("relevant_chunks"):
        return "generate"
    rewrite_count = int(state.get("rewrite_count") or 0)
    max_rewrites = int(state.get("max_rewrites") or 2)
    if rewrite_count < max_rewrites:
        return "rewrite_query"
    # Out of rewrite budget: generate still runs and returns the no-match answer.
    return "generate"
