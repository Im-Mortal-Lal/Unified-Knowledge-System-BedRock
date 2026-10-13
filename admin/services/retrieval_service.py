import json
import logging
import numpy as np

from services.s3_service import (
    list_embedding_objects,
    get_object
)


# ============================================================
# IN-MEMORY EMBEDDING CACHE
# ============================================================

# Structure:
#
# {
#     "document_id": [
#         {
#             "embedding": numpy_array,
#             "text": "...",
#             "metadata": {...},
#             "document_id": "...",
#             "chunk_id": "...",
#             "filename": "..."
#         }
#     ]
# }
#
_embedding_cache = {}
logger = logging.getLogger(__name__)


# ============================================================
# LOAD DOCUMENT EMBEDDINGS
# ============================================================

def load_document_embeddings(document_id):

    # --------------------------------------------------------
    # Return cached embeddings if already loaded
    # --------------------------------------------------------

    if document_id in _embedding_cache:

        return _embedding_cache[document_id]

    # --------------------------------------------------------
    # Load from S3
    # --------------------------------------------------------

    objects = list_embedding_objects(
        document_id
    )

    chunks = []

    for obj in objects:

        key = obj["Key"]

        try:

            raw_data = get_object(
                key
            )

            chunk = json.loads(
                raw_data.decode("utf-8")
            )

            if chunk.get("document_id") != document_id:
                logger.warning("Skipped a chunk with inconsistent document metadata")
                continue

            chunks.append({

                "embedding": np.asarray(
                    chunk["embedding"],
                    dtype=np.float32
                ),

                "text":
                    chunk["text"],

                "metadata":
                    chunk["metadata"],

                "document_id":
                    chunk["document_id"],

                "chunk_id":
                    chunk["chunk_id"],

                "filename":
                    chunk.get("filename")
            })

        except Exception as exc:
            logger.warning(
                "Unable to load a document chunk (%s)",
                type(exc).__name__
            )

    # --------------------------------------------------------
    # Store in memory
    # --------------------------------------------------------

    _embedding_cache[
        document_id
    ] = chunks

    return chunks


# ============================================================
# CLEAR CACHE
# ============================================================

def clear_document_cache(
    document_id=None
):

    # --------------------------------------------------------
    # Clear everything
    # --------------------------------------------------------

    if document_id is None:

        _embedding_cache.clear()

        return

    # --------------------------------------------------------
    # Clear one document
    # --------------------------------------------------------

    _embedding_cache.pop(
        document_id,
        None
    )


# ============================================================
# RETRIEVE DOCUMENTS
# ============================================================

def retrieve_documents(
    query_embedding,
    document_ids,
    top_k=5
):

    # --------------------------------------------------------
    # Collect chunks from requested documents
    # --------------------------------------------------------

    all_chunks = []

    for document_id in document_ids:

        chunks = load_document_embeddings(
            document_id
        )

        all_chunks.extend(
            chunks
        )

    # --------------------------------------------------------
    # No chunks available
    # --------------------------------------------------------

    if not all_chunks:

        return []

    # --------------------------------------------------------
    # Build embedding matrix
    #
    # Shape:
    #
    #     number_of_chunks × embedding_dimensions
    #
    # --------------------------------------------------------

    embedding_matrix = np.vstack(
        [
            chunk["embedding"]
            for chunk in all_chunks
        ]
    )

    # --------------------------------------------------------
    # Convert query embedding to NumPy
    # --------------------------------------------------------

    query_vector = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Normalize query vector
    # --------------------------------------------------------

    query_norm = np.linalg.norm(
        query_vector
    )

    if query_norm == 0:

        return []

    query_vector = (
        query_vector /
        query_norm
    )

    # --------------------------------------------------------
    # Normalize document vectors
    # --------------------------------------------------------

    embedding_norms = np.linalg.norm(
        embedding_matrix,
        axis=1,
        keepdims=True
    )

    # Prevent division by zero

    embedding_norms[
        embedding_norms == 0
    ] = 1.0

    normalized_embeddings = (
        embedding_matrix /
        embedding_norms
    )

    # --------------------------------------------------------
    # Cosine similarity
    #
    # Because vectors are normalized:
    #
    # cosine similarity =
    # normalized_vector · normalized_query
    #
    # NumPy performs this much faster than
    # Python loops.
    # --------------------------------------------------------

    scores = (
        normalized_embeddings
        @ query_vector
    )

    # --------------------------------------------------------
    # Make sure top_k is valid
    # --------------------------------------------------------

    top_k = min(
        top_k,
        len(scores)
    )

    if top_k <= 0:

        return []

    # --------------------------------------------------------
    # Find top K
    #
    # np.argpartition avoids sorting every
    # single result.
    # --------------------------------------------------------

    top_indices = np.argpartition(
        scores,
        -top_k
    )[-top_k:]

    # --------------------------------------------------------
    # Sort only top K results
    # --------------------------------------------------------

    top_indices = top_indices[
        np.argsort(
            scores[top_indices]
        )[::-1]
    ]

    # --------------------------------------------------------
    # Build final results
    # --------------------------------------------------------

    results = []

    for index in top_indices:

        chunk = all_chunks[index]

        results.append({

            "score":
                float(scores[index]),

            "text":
                chunk["text"],

            "metadata":
                chunk["metadata"],

            "document_id":
                chunk["document_id"],

            "chunk_id":
                chunk["chunk_id"],

            "filename":
                chunk["filename"]
        })

    return results