import json
import logging

import numpy as np

from services.faiss_store import index_matches_chunks, persist_document_index
from services.hybrid_retrieval import rank_chunks
from services.s3_service import get_object, list_embedding_objects


# In-memory cache of chunk records loaded from S3 or the local storage fallback.
# FAISS ranking happens after this load so existing cache tests still apply.
_embedding_cache = {}
logger = logging.getLogger(__name__)


def load_document_embeddings(document_id):
    if document_id in _embedding_cache:
        return _embedding_cache[document_id]

    objects = list_embedding_objects(document_id)
    chunks = []
    for obj in objects:
        key = obj["Key"]
        try:
            raw_data = get_object(key)
            chunk = json.loads(raw_data.decode("utf-8"))
            if chunk.get("document_id") != document_id:
                logger.warning("Skipped a chunk with inconsistent document metadata")
                continue
            chunks.append(
                {
                    "embedding": np.asarray(chunk["embedding"], dtype=np.float32),
                    "text": chunk["text"],
                    "metadata": chunk.get("metadata") or {},
                    "document_id": chunk["document_id"],
                    "chunk_id": chunk["chunk_id"],
                    "filename": chunk.get("filename"),
                }
            )
        except Exception as exc:
            logger.warning(
                "Unable to load a document chunk (%s)",
                type(exc).__name__,
            )

    _embedding_cache[document_id] = chunks
    if chunks:
        try:
            if not index_matches_chunks(document_id, chunks):
                persist_document_index(document_id, chunks)
        except Exception as exc:
            logger.warning("Unable to persist a FAISS index (%s)", type(exc).__name__)
    return chunks


def clear_document_cache(document_id=None):
    if document_id is None:
        _embedding_cache.clear()
        return
    _embedding_cache.pop(document_id, None)
    try:
        from services.faiss_store import delete_document_index

        delete_document_index(document_id)
    except Exception as exc:
        logger.warning("Unable to delete a FAISS index (%s)", type(exc).__name__)


def retrieve_documents(query_embedding, document_ids, top_k=5, query_text=None):
    """Search selected documents.

    `RETRIEVAL_MODE=hybrid` fuses FAISS and BM25 with reciprocal rank fusion.
    `vector` and `bm25` keep a single ranker. Callers that omit `query_text`
    still get the original FAISS ranking.
    """
    all_chunks = []
    for document_id in document_ids:
        all_chunks.extend(load_document_embeddings(document_id))

    if not all_chunks:
        return []

    query_vector = np.asarray(query_embedding, dtype=np.float32)
    if query_vector.ndim != 1 or float(np.linalg.norm(query_vector)) == 0.0:
        if not (query_text and str(query_text).strip()):
            return []

    return rank_chunks(
        query_vector,
        all_chunks,
        top_k=top_k,
        query_text=query_text,
    )
