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


def load_document_index(document_id: str):
    index_path, meta_path = _paths(document_id)
    if not index_path.exists() or not meta_path.exists():
        return None, []
    index = faiss.read_index(str(index_path))
    chunks = json.loads(meta_path.read_text(encoding="utf-8"))
    for chunk in chunks:
        chunk["embedding"] = np.asarray(chunk["embedding"], dtype=np.float32)
    return index, chunks


def delete_document_index(document_id: str) -> None:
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


def search_persisted(document_ids: list[str], query_embedding, top_k: int = 5) -> list[dict]:
    combined = []
    for document_id in document_ids:
        _index, chunks = load_document_index(document_id)
        combined.extend(chunks)
    return search_vectors(query_embedding, combined, top_k=top_k)
