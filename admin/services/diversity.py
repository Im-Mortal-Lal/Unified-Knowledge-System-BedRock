"""Keep one dense page from filling the whole candidate list.

MAX_CHUNKS_PER_PAGE (default 2) caps how many chunks one page may contribute.
MMR then prefers a chunk that is relevant and not a near-duplicate of a chunk
already kept. Chunks with no page number are not capped against each other.
"""

from __future__ import annotations

import os
import re


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def max_chunks_per_page() -> int:
    try:
        value = int(os.getenv("MAX_CHUNKS_PER_PAGE", "2"))
    except ValueError:
        return 2
    return max(1, value)


def chunk_page(chunk: dict):
    metadata = chunk.get("metadata") or {}
    for key in ("page_number", "page", "page_label"):
        value = metadata.get(key)
        if value is None or value == "":
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    return None


def _tokens(text: str) -> set[str]:
    return {token for token in _TOKEN_RE.findall((text or "").lower()) if len(token) > 2}


def _similarity(left: dict, right: dict) -> float:
    left_tokens = _tokens(left.get("text") or "")
    right_tokens = _tokens(right.get("text") or "")
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def diversify_chunks(chunks: list[dict], top_k: int, lambda_mult: float = 0.7) -> list[dict]:
    if top_k <= 0 or not chunks:
        return []
    cap = max_chunks_per_page()
    remaining = list(chunks)
    selected: list[dict] = []
    page_counts: dict = {}

    def allowed(chunk: dict) -> bool:
        page = chunk_page(chunk)
        if page is None:
            return True
        return page_counts.get(page, 0) < cap

    while remaining and len(selected) < top_k:
        best = None
        best_score = None
        for index, chunk in enumerate(remaining):
            if not allowed(chunk):
                continue
            relevance = 1.0 / (1.0 + index)
            redundancy = max((_similarity(chunk, chosen) for chosen in selected), default=0.0)
            score = (lambda_mult * relevance) - ((1.0 - lambda_mult) * redundancy)
            if best is None or score > best_score:
                best = chunk
                best_score = score
        if best is None:
            # Do not break the page cap just to fill top_k. A one-page document
            # still returns up to the cap, which is enough for grading.
            break
        selected.append(best)
        remaining.remove(best)
        page = chunk_page(best)
        if page is not None:
            page_counts[page] = page_counts.get(page, 0) + 1
    return selected


def merge_candidates(groups: list[list[dict]]) -> list[dict]:
    """Deduplicate by document and chunk, keeping the stronger fused score."""
    best: dict[tuple, dict] = {}
    for group in groups:
        for chunk in group or []:
            key = (chunk.get("document_id"), chunk.get("chunk_id"))
            previous = best.get(key)
            score = float(chunk.get("rrf_score") or chunk.get("score") or 0.0)
            if previous is None:
                best[key] = dict(chunk)
                continue
            previous_score = float(previous.get("rrf_score") or previous.get("score") or 0.0)
            if score > previous_score:
                merged = {**previous, **chunk}
                best[key] = merged
    return sorted(
        best.values(),
        key=lambda item: float(item.get("rrf_score") or item.get("score") or 0.0),
        reverse=True,
    )
