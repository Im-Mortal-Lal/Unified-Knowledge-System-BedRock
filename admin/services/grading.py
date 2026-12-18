"""Relevance grading for retrieved chunks.

When GRADE_BACKEND=llm and a chat model is configured, the grader asks the LLM
whether a chunk can help answer the query. Offline runs and pytest use a
deterministic mix of retrieval score and lexical overlap so the rewrite loop
still executes without API keys.
"""

from __future__ import annotations

import os
import re

from services.privacy_service import redact_sensitive_data


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _min_retrieval_score() -> float:
    return float(os.getenv("GRADE_MIN_SCORE", "0.18"))


def _min_lexical_overlap() -> float:
    return float(os.getenv("GRADE_MIN_OVERLAP", "0.12"))


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall((text or "").lower()) if len(token) > 2}


def lexical_overlap(query: str, text: str) -> float:
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    text_tokens = _tokens(text)
    if not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)


def _aws_credentials_available() -> bool:
    try:
        import boto3

        return boto3.Session().get_credentials() is not None
    except Exception:
        return False


def resolve_grade_backend() -> str:
    configured = os.getenv("GRADE_BACKEND", "auto").strip().lower()
    if configured in {"lexical", "llm"}:
        return configured
    llm_backend = os.getenv("LLM_BACKEND", "auto").strip().lower()
    if llm_backend == "extractive":
        return "lexical"
    return "llm" if _aws_credentials_available() else "lexical"


def grade_chunk_lexical(query: str, chunk: dict) -> dict:
    retrieval_score = float(chunk.get("score") or 0.0)
    overlap = lexical_overlap(query, chunk.get("text") or "")
    relevant = retrieval_score >= _min_retrieval_score() or overlap >= _min_lexical_overlap()
    return {
        **chunk,
        "relevant": relevant,
        "grade": round(max(retrieval_score, overlap), 4),
        "lexical_overlap": round(overlap, 4),
        "grade_backend": "lexical",
    }


def grade_chunk_llm(query: str, chunk: dict, llm) -> dict:
    prompt = (
        "You grade whether a document chunk is relevant to a search query.\n"
        "Reply with only YES or NO.\n\n"
        f"Query: {redact_sensitive_data(query)}\n\n"
        f"Chunk: {redact_sensitive_data(chunk.get('text') or '')[:1500]}\n"
    )
    try:
        response = llm.invoke([("human", prompt)])
        content = response.content if isinstance(response.content, str) else str(response.content)
        relevant = content.strip().upper().startswith("Y")
        graded = grade_chunk_lexical(query, chunk)
        graded["relevant"] = relevant
        graded["grade_backend"] = "llm"
        return graded
    except Exception:
        return grade_chunk_lexical(query, chunk)


def grade_chunks(query: str, chunks: list[dict], llm=None) -> list[dict]:
    backend = resolve_grade_backend()
    graded = []
    for chunk in chunks:
        if backend == "llm" and llm is not None:
            graded.append(grade_chunk_llm(query, chunk, llm))
        else:
            graded.append(grade_chunk_lexical(query, chunk))
    return graded


def relevant_chunks(graded: list[dict]) -> list[dict]:
    return [chunk for chunk in graded if chunk.get("relevant")]
