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
    # Coverage is the stop condition: every sub-query is supported and no
    # cross-reference is still unresolved. A single relevant chunk is enough
    # for a one-part question, which keeps the old rewrite loop intact.
    if state.get("coverage_ok"):
        return "generate"
    rewrite_count = int(state.get("rewrite_count") or 0)
    max_rewrites = int(state.get("max_rewrites") or 2)
    hop_count = int(state.get("hop_count") or 0)
    max_hops = int(state.get("max_hops") or max_rewrites)
    if rewrite_count < max_rewrites and hop_count < max_hops:
        return "rewrite_query"
    # Out of hop budget: generate with whatever evidence was accumulated.
    return "generate"
