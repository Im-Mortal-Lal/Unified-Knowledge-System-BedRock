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
from services.coverage import assess_coverage, pages_covered
from services.diversity import diversify_chunks, merge_candidates
from services.grading import grade_chunks, relevant_chunks
from services.hybrid_retrieval import candidate_pool_size, resolve_retrieval_mode
from services.privacy_service import redact_sensitive_data
from services.query_context import (
    contextualize_with_backend,
    rewrite_with_backend,
    should_retrieve,
)
from services.query_decompose import decompose_with_backend
from services.rerank import rerank_chunks, resolve_rerank_backend
from services.toc_index import boost_chunks_with_toc, load_toc, toc_hits_for_query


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
    standalone = redact_sensitive_data(standalone)
    sub_queries, decompose_backend = decompose_with_backend(standalone, llm=chat_service.llm)
    max_rewrites = int(state.get("max_rewrites") or os.getenv("MAX_QUERY_REWRITES", "2"))
    return _with_timing(
        state,
        "contextualize_query",
        started,
        {
            "question": question,
            "standalone_query": standalone,
            "sub_queries": sub_queries or [standalone],
            "needs_retrieval": should_retrieve(question, document_ids),
            "rewrite_count": int(state.get("rewrite_count") or 0),
            "max_rewrites": max_rewrites,
            "hop_count": int(state.get("hop_count") or 0),
            "max_hops": int(state.get("max_hops") or os.getenv("MAX_RETRIEVAL_HOPS", str(max_rewrites))),
            "evidence_chunks": list(state.get("evidence_chunks") or []),
            "query_rewrite_backend": backend,
            "decompose_backend": decompose_backend,
            "retrieval_mode": resolve_retrieval_mode(),
        },
    )


def retrieve(state: RAGState) -> dict:
    """Search every active sub-query, then merge, boost from the TOC, and diversify."""
    started = time.perf_counter()
    chat_service = _chat_service()
    top_k = int(state.get("top_k") or 5)
    pool = candidate_pool_size(top_k)
    follow_up = (state.get("follow_up_query") or "").strip()
    hop_count = int(state.get("hop_count") or 0)
    if hop_count and follow_up:
        queries = [follow_up]
    else:
        queries = []
        seen = set()
        standalone = state.get("standalone_query") or state.get("question") or ""
        for candidate in [standalone, *(state.get("sub_queries") or [])]:
            cleaned = " ".join((candidate or "").split()).strip(" ?.")
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                queries.append(candidate.strip())
        if not queries:
            queries = [standalone]
    groups = []
    toc_hits = []
    document_ids = state.get("document_ids") or []
    for query in queries:
        query = redact_sensitive_data(query)
        query_embedding = chat_service.embeddings.embed_query(query)
        # Ask for the candidate pool, not just top_k, so a later page cap can
        # still see chunks that a dense first page would otherwise hide.
        groups.append(
            chat_service.retrieve_documents(
                query_embedding=query_embedding,
                document_ids=document_ids,
                top_k=pool,
                query_text=query,
            )
        )
        for document_id in document_ids:
            for hit in toc_hits_for_query(query, load_toc(document_id)):
                key = (hit.get("heading"), hit.get("page_start"), hit.get("page_end"))
                if key not in {(item.get("heading"), item.get("page_start"), item.get("page_end")) for item in toc_hits}:
                    toc_hits.append(hit)
    merged = merge_candidates(groups)
    boosted = boost_chunks_with_toc(merged, toc_hits)
    # Keep a wider diversified pool for the reranker. The page cap is applied
    # again after rerank so one page cannot refill the final list.
    results = diversify_chunks(boosted, top_k=max(top_k, pool))
    return _with_timing(
        state,
        "retrieve",
        started,
        {
            "retrieved_chunks": results,
            "retrieved_count": len(results),
            "retrieval_mode": resolve_retrieval_mode(),
            "toc_hits": toc_hits,
        },
    )


def rerank(state: RAGState) -> dict:
    """Reorder the retrieved pool before the relevance grader sees it."""
    started = time.perf_counter()
    chat_service = _chat_service()
    query = state.get("standalone_query") or state.get("question") or ""
    chunks = state.get("retrieved_chunks") or []
    top_k = int(state.get("top_k") or 5)
    ranked = rerank_chunks(
        query,
        chunks,
        top_k=max(top_k, len(chunks)),
        llm=chat_service.llm,
    )
    ranked = diversify_chunks(ranked, top_k=top_k)
    return _with_timing(
        state,
        "rerank",
        started,
        {
            "reranked_chunks": ranked,
            "reranked_count": len(ranked),
            "rerank_backend": (ranked[0].get("rerank_backend") if ranked else resolve_rerank_backend()),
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
    # Later hops search the follow-up reference, so grade against that query too.
    grade_query = state.get("follow_up_query") or query
    if int(state.get("hop_count") or 0) == 0:
        grade_query = query
    graded = grade_chunks(grade_query, pool, llm=chat_service.llm)
    kept = relevant_chunks(graded)
    evidence = list(state.get("evidence_chunks") or [])
    seen = {(chunk.get("document_id"), chunk.get("chunk_id")) for chunk in evidence}
    for chunk in kept:
        key = (chunk.get("document_id"), chunk.get("chunk_id"))
        if key not in seen:
            evidence.append(chunk)
            seen.add(key)
    coverage = assess_coverage(
        state.get("question") or query,
        state.get("sub_queries") or [query],
        evidence,
        llm=chat_service.llm,
    )
    return _with_timing(
        state,
        "grade_documents",
        started,
        {
            "graded_chunks": graded,
            "relevant_chunks": evidence,
            "evidence_chunks": evidence,
            "graded_count": len(graded),
            "relevant_count": len(evidence),
            "coverage_ok": bool(coverage.get("coverage_ok")),
            "missing_aspects": coverage.get("missing_aspects") or [],
            "follow_up_query": coverage.get("follow_up_query") or "",
            "pages_covered": coverage.get("pages_covered") or pages_covered(evidence),
            "coverage_backend": coverage.get("coverage_backend"),
        },
    )


def rewrite_query(state: RAGState) -> dict:
    """Broaden the search after a failed grade, then loop back to retrieve."""
    started = time.perf_counter()
    chat_service = _chat_service()
    rewrite_count = int(state.get("rewrite_count") or 0) + 1
    hop_count = int(state.get("hop_count") or 0) + 1
    follow_up = (state.get("follow_up_query") or "").strip()
    if follow_up and state.get("evidence_chunks"):
        # A covered first hop still needs the referenced appendix, schedule, or page.
        rewritten, backend = follow_up, "coverage"
    else:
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
            "follow_up_query": redact_sensitive_data(rewritten),
            "rewrite_count": rewrite_count,
            "hop_count": hop_count,
            "query_rewrite_backend": backend,
        },
    )


def generate(state: RAGState) -> dict:
    """Write a grounded answer and attach structured citations."""
    started = time.perf_counter()
    chat_service = _chat_service()
    question = state.get("question") or ""
    history = state.get("conversation_history") or []
    chunks = list(state.get("evidence_chunks") or state.get("relevant_chunks") or [])
    def _page_sort(chunk):
        metadata = chunk.get("metadata") or {}
        raw = metadata.get("page_number", metadata.get("page", 0))
        try:
            page = int(raw)
        except (TypeError, ValueError):
            page = 0
        return (str(chunk.get("filename") or chunk.get("document_id") or ""), page)

    chunks.sort(key=_page_sort)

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

    from services.parent_context import expand_parent_context

    citations = format_citations(chunks)
    generation_chunks = expand_parent_context(chunks)
    answer = chat_service.generate_grounded_answer(question, generation_chunks, history)
    grounding_ok = chat_service.lightweight_grounding_check(answer, generation_chunks)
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
