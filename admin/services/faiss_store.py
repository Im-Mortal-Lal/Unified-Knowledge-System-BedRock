"""FAISS indexes persisted per document.

Each uploaded document gets its own IndexFlatIP over L2-normalized vectors, so
inner product is cosine similarity. Indexes live on disk under FAISS_INDEX_DIR
and can be rebuilt from the chunk records stored in S3 or the local fallback.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import faiss
import numpy as np


# Loaded indexes stay in process memory after the first disk read. Persist and
# delete clear the entry so a re-upload cannot serve a stale IndexFlatIP.
_loaded_indexes: dict[str, tuple[tuple[int, int], object, list[dict]]] = {}


def index_dir() -> Path:
    path = Path(os.getenv("FAISS_INDEX_DIR", "data/faiss"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def _paths(document_id: str) -> tuple[Path, Path]:
    safe_id = "".join(ch for ch in document_id if ch.isalnum() or ch in {"-", "_"})
    root = index_dir()
    return root / f"{safe_id}.faiss", root / f"{safe_id}.meta.json"


def _normalize(matrix: np.ndarray) -> np.ndarray:
    vectors = np.asarray(matrix, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    faiss.normalize_L2(vectors)
    return vectors


def persist_document_index(document_id: str, chunks: list[dict]) -> None:
    if not chunks:
        return
    embeddings = np.vstack(
        [np.asarray(chunk["embedding"], dtype=np.float32) for chunk in chunks]
    )
    vectors = _normalize(embeddings)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    index_path, meta_path = _paths(document_id)
    faiss.write_index(index, str(index_path))
    serializable = []
    for chunk in chunks:
        serializable.append(
            {
                "document_id": chunk.get("document_id", document_id),
                "chunk_id": chunk["chunk_id"],
                "filename": chunk.get("filename"),
                "text": chunk["text"],
                "metadata": chunk.get("metadata") or {},
                "embedding": np.asarray(chunk["embedding"], dtype=np.float32).tolist(),
            }
        )
    meta_path.write_text(json.dumps(serializable), encoding="utf-8")
    _loaded_indexes.pop(document_id, None)


def load_document_index(document_id: str):
    index_path, meta_path = _paths(document_id)
    if not index_path.exists() or not meta_path.exists():
        _loaded_indexes.pop(document_id, None)
        return None, []
    stamp = (index_path.stat().st_mtime_ns, meta_path.stat().st_mtime_ns)
    cached = _loaded_indexes.get(document_id)
    if cached and cached[0] == stamp:
        return cached[1], cached[2]
    index = faiss.read_index(str(index_path))
    chunks = json.loads(meta_path.read_text(encoding="utf-8"))
    for chunk in chunks:
        chunk["embedding"] = np.asarray(chunk["embedding"], dtype=np.float32)
    _loaded_indexes[document_id] = (stamp, index, chunks)
    return index, chunks


def delete_document_index(document_id: str) -> None:
    _loaded_indexes.pop(document_id, None)
    for path in _paths(document_id):
        if path.exists():
            path.unlink()


def search_vectors(query_embedding, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Rank already-loaded chunks with FAISS. Used when a persisted index is missing."""
    if not chunks or top_k <= 0:
        return []
    query = np.asarray(query_embedding, dtype=np.float32)
    if query.ndim != 1 or float(np.linalg.norm(query)) == 0.0:
        return []
    embeddings = np.vstack(
        [np.asarray(chunk["embedding"], dtype=np.float32) for chunk in chunks]
    )
    if embeddings.shape[1] != query.shape[0]:
        return []
    vectors = _normalize(embeddings)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    query_matrix = _normalize(query)
    limit = min(top_k, len(chunks))
    scores, indices = index.search(query_matrix, limit)
    results = []
    for score, index_id in zip(scores[0], indices[0]):
        if index_id < 0:
            continue
        chunk = chunks[int(index_id)]
        results.append({**chunk, "score": float(score)})
    return results


def index_matches_chunks(document_id: str, chunks: list[dict]) -> bool:
    _index, stored = load_document_index(document_id)
    if _index is None:
        return False
    stored_ids = [chunk.get("chunk_id") for chunk in stored]
    current_ids = [chunk.get("chunk_id") for chunk in chunks]
    return stored_ids == current_ids and _index.ntotal == len(chunks)


def search_persisted(document_ids: list[str], query_embedding, top_k: int = 5) -> list[dict]:
    """Search the on-disk IndexFlatIP for each document and merge by cosine score."""
    query = np.asarray(query_embedding, dtype=np.float32)
    if top_k <= 0 or query.ndim != 1 or float(np.linalg.norm(query)) == 0.0:
        return []
    query_matrix = _normalize(query)
    combined = []
    for document_id in document_ids:
        index, chunks = load_document_index(document_id)
        if index is None or not chunks or index.ntotal != len(chunks):
            return []
        if index.d != query_matrix.shape[1]:
            return []
        limit = min(top_k, len(chunks))
        scores, indices = index.search(query_matrix, limit)
        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue
            chunk = chunks[int(index_id)]
            combined.append({**chunk, "score": float(score)})
    combined.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    return combined[:top_k]
