"""FAISS + BM25 fusion.

Vector search stays on the existing per-document FAISS indexes. BM25 is a small
pure-Python scorer over the same chunk text, so Windows and offline pytest runs
do not need an extra search package. Reciprocal rank fusion combines the two
ranked lists without forcing their raw scores onto one scale.
"""

from __future__ import annotations

import math
import os
import re

from services.faiss_store import index_matches_chunks, search_persisted, search_vectors


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def resolve_retrieval_mode() -> str:
    mode = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    if mode in {"hybrid", "vector", "bm25"}:
        return mode
    return "hybrid"


def candidate_pool_size(top_k: int) -> int:
    configured = int(os.getenv("RETRIEVAL_CANDIDATE_POOL", "20"))
    return max(top_k, configured)


def rrf_k() -> int:
    value = int(os.getenv("RRF_K", "60"))
    return value if value > 0 else 60


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    tokenized = [tokenize(document) for document in documents]
    count = len(tokenized)
    if count == 0:
        return []
    average_length = sum(len(tokens) for tokens in tokenized) / count or 1.0
    document_frequency: dict[str, int] = {}
    for tokens in tokenized:
        for term in set(tokens):
            document_frequency[term] = document_frequency.get(term, 0) + 1

    query_terms = tokenize(query)
    scores = []
    for tokens in tokenized:
        frequencies: dict[str, int] = {}
        for term in tokens:
            frequencies[term] = frequencies.get(term, 0) + 1
        length = len(tokens) or 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term)
            if not frequency:
                continue
            seen = document_frequency.get(term, 0)
            idf = math.log(1 + (count - seen + 0.5) / (seen + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += idf * (frequency * (k1 + 1)) / denominator
        scores.append(score)
    return scores


def _rrf(rankings: list[list[str]], constant: int) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (constant + rank)
    return fused


def _copy_result(chunk: dict, **extra) -> dict:
    result = {
        "score": float(chunk.get("score") or 0.0),
        "text": chunk.get("text") or "",
        "metadata": chunk.get("metadata") or {},
        "document_id": chunk.get("document_id"),
        "chunk_id": chunk.get("chunk_id"),
        "filename": chunk.get("filename"),
    }
    result.update(extra)
    return result


def _vector_rank(query_embedding, chunks: list[dict], limit: int) -> list[dict]:
    document_ids = []
    for chunk in chunks:
        document_id = chunk.get("document_id")
        if document_id and document_id not in document_ids:
            document_ids.append(document_id)
    ranked = []
    if document_ids and all(
        index_matches_chunks(document_id, [chunk for chunk in chunks if chunk.get("document_id") == document_id])
        for document_id in document_ids
    ):
        ranked = search_persisted(document_ids, query_embedding, top_k=limit)
    if not ranked:
        ranked = search_vectors(query_embedding, chunks, top_k=limit)
    results = []
    for chunk in ranked:
        results.append(
            _copy_result(
                chunk,
                score=float(chunk.get("score") or 0.0),
                vector_score=float(chunk.get("score") or 0.0),
            )
        )
    return results


def _bm25_rank(query_text: str, chunks: list[dict], limit: int) -> list[dict]:
    scores = bm25_scores(query_text, [chunk.get("text") or "" for chunk in chunks])
    order = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)
    results = []
    for index in order:
        if scores[index] <= 0:
            break
        chunk = chunks[index]
        results.append(
            _copy_result(
                chunk,
                score=float(scores[index]),
                bm25_score=float(scores[index]),
            )
        )
        if len(results) >= limit:
            break
    return results


def rank_chunks(query_embedding, chunks: list[dict], top_k: int = 5, query_text: str | None = None) -> list[dict]:
    """Rank loaded chunks. `retrieve_documents` and the eval runner both use this."""
    if not chunks or top_k <= 0:
        return []
    mode = resolve_retrieval_mode()
    query_text = (query_text or "").strip()
    if mode == "bm25" and query_text:
        return _bm25_rank(query_text, chunks, top_k)
    if mode != "hybrid" or not query_text:
        return _vector_rank(query_embedding, chunks, top_k)

    pool = candidate_pool_size(top_k)
    vector_hits = _vector_rank(query_embedding, chunks, pool)
    lexical_hits = _bm25_rank(query_text, chunks, pool)
    if not vector_hits:
        return lexical_hits[:top_k]
    if not lexical_hits:
        return vector_hits[:top_k]

    by_id = {}
    for hit in lexical_hits:
        by_id[hit["chunk_id"]] = dict(hit)
    for hit in vector_hits:
        previous = by_id.get(hit["chunk_id"], {})
        merged = {**previous, **hit}
        if "bm25_score" in previous:
            merged["bm25_score"] = previous["bm25_score"]
        by_id[hit["chunk_id"]] = merged
    fused = _rrf(
        [
            [hit["chunk_id"] for hit in vector_hits],
            [hit["chunk_id"] for hit in lexical_hits],
        ],
        rrf_k(),
    )
    ordered = sorted(fused, key=lambda chunk_id: fused[chunk_id], reverse=True)[:top_k]
    results = []
    for chunk_id in ordered:
        hit = by_id[chunk_id]
        vector_score = hit.get("vector_score")
        # Keep a similarity-like score for graders and citations. Order is RRF.
        display_score = float(vector_score) if vector_score is not None else float(hit.get("score") or 0.0)
        results.append(
            {
                **hit,
                "score": display_score,
                "rrf_score": float(fused[chunk_id]),
                "retrieval_mode": "hybrid",
            }
        )
    return results
