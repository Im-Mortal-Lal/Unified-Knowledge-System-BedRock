import numpy as np

from services.embedding_service import LocalEmbeddings
from services.faiss_store import load_document_index, persist_document_index, search_vectors
from services.retrieval_service import clear_document_cache, retrieve_documents


def test_local_embeddings_are_deterministic_and_normalized():
    embedder = LocalEmbeddings()
    first = embedder.embed_query("FAISS IndexFlatIP cosine similarity")
    second = embedder.embed_query("FAISS IndexFlatIP cosine similarity")
    assert first == second
    assert abs(float(np.linalg.norm(first)) - 1.0) < 1e-5


def test_faiss_persist_and_search_ranks_the_matching_chunk(tmp_path, monkeypatch):
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path))
    embedder = LocalEmbeddings()
    chunks = [
        {
            "document_id": "doc-faiss",
            "chunk_id": "c1",
            "filename": "faiss_indexing.pdf",
            "text": "FAISS IndexFlatIP ranks L2-normalized vectors.",
            "metadata": {"page": 1},
            "embedding": embedder.embed_query("FAISS IndexFlatIP ranks L2-normalized vectors."),
        },
        {
            "document_id": "doc-faiss",
            "chunk_id": "c2",
            "filename": "faiss_indexing.pdf",
            "text": "CSV uploads require a header row and UTF-8 encoding.",
            "metadata": {"page": 2},
            "embedding": embedder.embed_query("CSV uploads require a header row and UTF-8 encoding."),
        },
    ]
    persist_document_index("doc-faiss", chunks)
    _index, loaded = load_document_index("doc-faiss")
    assert len(loaded) == 2
    hits = search_vectors(embedder.embed_query("How does IndexFlatIP rank vectors?"), loaded, top_k=1)
    assert hits[0]["chunk_id"] == "c1"


def test_retrieve_documents_uses_faiss_and_respects_top_k(monkeypatch):
    clear_document_cache()
    chunks = [
        {
            "embedding": np.asarray([1.0, 0.0], dtype=np.float32),
            "text": "best",
            "metadata": {"page": 1},
            "document_id": "doc-1",
            "chunk_id": "one",
            "filename": "synthetic.pdf",
        },
        {
            "embedding": np.asarray([0.0, 1.0], dtype=np.float32),
            "text": "other",
            "metadata": {"page": 2},
            "document_id": "doc-1",
            "chunk_id": "two",
            "filename": "synthetic.pdf",
        },
    ]
    monkeypatch.setattr(
        "services.retrieval_service.load_document_embeddings",
        lambda document_id: chunks,
    )
    results = retrieve_documents([1.0, 0.0], ["doc-1"], top_k=1)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "one"
    assert results[0]["score"] > 0.9
