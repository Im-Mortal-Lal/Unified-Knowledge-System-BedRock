"""Rerank a retrieved candidate pool before grading.

`RERANK_BACKEND=lexical` is deterministic and is the offline default. `llm`
asks the configured chat model to order chunk ids. `cross_encoder` scores each
`(query, chunk)` pair with a local cross-encoder when the package and cached
weights are available. `auto` uses a cached cross-encoder when one is already
on disk, otherwise the LLM when Bedrock is available, otherwise lexical.
Missing packages, missing weights, and model errors fall back without crashing.
Offline pytest does not download cross-encoder weights unless
`CROSS_ENCODER_ALLOW_DOWNLOAD=1`.
"""

from __future__ import annotations

import os
import re

from services.grading import lexical_overlap


_TOKEN_RE = re.compile(r"[a-z0-9]+")


_CROSS_ENCODER = None
_CROSS_ENCODER_NAME = None


def cross_encoder_model_name() -> str:
    return os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2").strip()


def _download_allowed() -> bool:
    return os.getenv("CROSS_ENCODER_ALLOW_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}


def cross_encoder_weights_cached(model_name: str | None = None) -> bool:
    model_name = model_name or cross_encoder_model_name()
    slug = "models--" + model_name.replace("/", "--")
    roots = []
    for key in ("HUGGINGFACE_HUB_CACHE", "HF_HOME", "SENTENCE_TRANSFORMERS_HOME"):
        value = os.getenv(key)
        if value:
            roots.append(value)
    roots.append(os.path.expanduser("~/.cache/huggingface/hub"))
    roots.append(os.path.expanduser("~/.cache/torch/sentence_transformers"))
    for root in roots:
        candidate = os.path.join(root, slug)
        if os.path.isdir(candidate):
            return True
        direct = os.path.join(root, model_name.replace("/", "_"))
        if os.path.isdir(direct):
            return True
    return False


def cross_encoder_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except Exception:
        return False
    return _download_allowed() or cross_encoder_weights_cached()


def resolve_rerank_backend() -> str:
    configured = os.getenv("RERANK_BACKEND", "auto").strip().lower()
    if configured in {"lexical", "llm"}:
        return configured
    if configured == "cross_encoder":
        return "cross_encoder" if cross_encoder_available() else _fallback_rerank_backend()
    if configured == "auto" and cross_encoder_available():
        return "cross_encoder"
    return _fallback_rerank_backend()


def _fallback_rerank_backend() -> str:
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "extractive":
        return "lexical"
    try:
        import boto3

        if boto3.Session().get_credentials() is None:
            return "lexical"
    except Exception:
        return "lexical"
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "bedrock":
        return "llm"
    return "lexical"


def _coverage(query: str, text: str) -> float:
    query_tokens = {token for token in _TOKEN_RE.findall((query or "").lower()) if len(token) > 2}
    if not query_tokens:
        return 0.0
    haystack = (text or "").lower()
    hits = sum(1 for token in query_tokens if token in haystack)
    return hits / len(query_tokens)


def _phrase_bonus(query: str, text: str) -> float:
    needle = " ".join((query or "").lower().split())
    if len(needle) < 8:
        return 0.0
    return 1.0 if needle in " ".join((text or "").lower().split()) else 0.0


def lexical_rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    scored = []
    for chunk in chunks:
        text = chunk.get("text") or ""
        fused = float(chunk.get("rrf_score") or 0.0)
        retrieval = float(chunk.get("vector_score") if chunk.get("vector_score") is not None else chunk.get("score") or 0.0)
        overlap = lexical_overlap(query, text)
        coverage = _coverage(query, text)
        phrase = _phrase_bonus(query, text)
        # Blend exact coverage with the fused retrieval score. The original
        # retrieval score stays on the chunk so grading thresholds still apply.
        rerank_score = 0.4 * coverage + 0.25 * overlap + 0.2 * phrase + 0.15 * min(max(retrieval, 0.0), 1.0) + fused
        scored.append({**chunk, "rerank_score": round(rerank_score, 6), "rerank_backend": "lexical"})
    scored.sort(key=lambda item: item["rerank_score"], reverse=True)
    return scored[:top_k] if top_k > 0 else []


def _response_text(response) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return ""


def llm_rerank(query: str, chunks: list[dict], llm, top_k: int) -> list[dict]:
    if not chunks:
        return []
    catalog = "\n".join(
        f"{chunk.get('chunk_id')}: {(chunk.get('text') or '')[:400]}"
        for chunk in chunks
    )
    prompt = (
        "Order these chunks from most relevant to least relevant for the query. "
        "Reply with chunk ids only, one per line, best first. Do not explain.\n\n"
        f"Query: {query}\n\n{catalog}"
    )
    try:
        ordered_text = _response_text(llm.invoke([("human", prompt)]))
        wanted = []
        known = {chunk.get("chunk_id"): chunk for chunk in chunks}
        for line in ordered_text.splitlines():
            token = line.strip().lstrip("-").strip()
            if token in known and token not in wanted:
                wanted.append(token)
        if not wanted:
            return lexical_rerank(query, chunks, top_k)
        ranked = []
        for chunk_id in wanted:
            ranked.append({**known[chunk_id], "rerank_score": float(len(wanted) - len(ranked)), "rerank_backend": "llm"})
        for chunk in chunks:
            if chunk.get("chunk_id") not in wanted:
                ranked.append({**chunk, "rerank_score": 0.0, "rerank_backend": "llm"})
        return ranked[:top_k]
    except Exception:
        return lexical_rerank(query, chunks, top_k)


def _passage(chunk: dict) -> str:
    metadata = chunk.get("metadata") or {}
    return metadata.get("raw_text") or chunk.get("text") or ""


def cross_encoder_rerank(query: str, chunks: list[dict], top_k: int) -> list[dict]:
    global _CROSS_ENCODER, _CROSS_ENCODER_NAME
    model_name = cross_encoder_model_name()
    if _CROSS_ENCODER is None or _CROSS_ENCODER_NAME != model_name:
        from sentence_transformers import CrossEncoder

        kwargs = {}
        if not _download_allowed():
            kwargs["local_files_only"] = True
        _CROSS_ENCODER = CrossEncoder(model_name, **kwargs)
        _CROSS_ENCODER_NAME = model_name
    pairs = [(query, _passage(chunk)) for chunk in chunks]
    scores = _CROSS_ENCODER.predict(pairs)
    ranked = []
    for chunk, score in zip(chunks, scores):
        ranked.append(
            {
                **chunk,
                "rerank_score": round(float(score), 6),
                "rerank_backend": "cross_encoder",
            }
        )
    ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return ranked[:top_k] if top_k > 0 else []


def rerank_chunks(query: str, chunks: list[dict], top_k: int, llm=None) -> list[dict]:
    if not chunks:
        return []
    backend = resolve_rerank_backend()
    if backend == "cross_encoder":
        try:
            return cross_encoder_rerank(query, chunks, top_k)
        except Exception:
            backend = _fallback_rerank_backend()
    if backend == "llm" and llm is not None:
        return llm_rerank(query, chunks, llm, top_k)
    return lexical_rerank(query, chunks, top_k)
