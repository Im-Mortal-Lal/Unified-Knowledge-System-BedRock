from pathlib import Path

import numpy as np

from eval.hard_benchmark import HARD_DIR, build_hard_benchmark
from services.embedding_service import LocalEmbeddings
from services.faiss_store import (
    delete_document_index,
    index_matches_chunks,
    load_document_index,
    persist_document_index,
    search_persisted,
)
from services.parent_context import expand_parent_context
from services.pdf_service import extract_pdf_pages, process_pdf
from services.rerank import rerank_chunks, resolve_rerank_backend
from services.retrieval_service import clear_document_cache, load_document_embeddings


def _reset_cross_encoder():
    import services.rerank as rerank

    rerank._CROSS_ENCODER = None
    rerank._CROSS_ENCODER_NAME = None


def test_cross_encoder_rerank_orders_by_joint_scores(monkeypatch):
    monkeypatch.setenv("RERANK_BACKEND", "cross_encoder")
    monkeypatch.setattr("services.rerank.cross_encoder_available", lambda: True)
    _reset_cross_encoder()

    class FakeCrossEncoder:
        def predict(self, pairs):
            return [0.15 if "banana" in passage.lower() else 0.91 for _query, passage in pairs]

    import services.rerank as rerank

    rerank._CROSS_ENCODER = FakeCrossEncoder()
    rerank._CROSS_ENCODER_NAME = rerank.cross_encoder_model_name()
    chunks = [
        {
            "chunk_id": "weak",
            "text": "[notes.pdf | page 1]\nBananas are yellow.",
            "metadata": {"raw_text": "Bananas are yellow."},
            "score": 0.8,
        },
        {
            "chunk_id": "strong",
            "text": "[notes.pdf | page 2]\nThe rewrite loop is capped at two retries.",
            "metadata": {"raw_text": "The rewrite loop is capped at two retries."},
            "score": 0.2,
        },
    ]
    ranked = rerank_chunks("What is the rewrite loop cap?", chunks, top_k=2)
    assert ranked[0]["chunk_id"] == "strong"
    assert ranked[0]["rerank_backend"] == "cross_encoder"
    assert ranked[0]["score"] == 0.2
    _reset_cross_encoder()


def test_cross_encoder_falls_back_when_model_is_unavailable(monkeypatch):
    monkeypatch.setenv("RERANK_BACKEND", "cross_encoder")
    monkeypatch.setenv("LLM_BACKEND", "extractive")
    monkeypatch.delenv("CROSS_ENCODER_ALLOW_DOWNLOAD", raising=False)
    monkeypatch.setattr("services.rerank.cross_encoder_available", lambda: False)
    _reset_cross_encoder()
    assert resolve_rerank_backend() == "lexical"
    chunks = [
        {"chunk_id": "weak", "text": "Bananas are yellow fruit.", "score": 0.9, "vector_score": 0.9},
        {
            "chunk_id": "strong",
            "text": "The rewrite loop is capped at two retries.",
            "score": 0.2,
            "vector_score": 0.2,
        },
    ]
    ranked = rerank_chunks("What is the rewrite loop cap?", chunks, top_k=2)
    assert ranked[0]["chunk_id"] == "strong"
    assert ranked[0]["rerank_backend"] == "lexical"


def test_auto_rerank_does_not_download_cross_encoder_weights(monkeypatch):
    monkeypatch.setenv("RERANK_BACKEND", "auto")
    monkeypatch.setenv("LLM_BACKEND", "extractive")
    monkeypatch.delenv("CROSS_ENCODER_ALLOW_DOWNLOAD", raising=False)
    monkeypatch.setattr("services.rerank.cross_encoder_weights_cached", lambda model_name=None: False)
    assert resolve_rerank_backend() == "lexical"


def test_contextual_headers_and_parent_child_chunks():
    from eval.build_corpus import SAMPLE_DIR, main as build_corpus

    if not any(SAMPLE_DIR.glob("*.pdf")):
        build_corpus()
    parsed = process_pdf((SAMPLE_DIR / "rag_pipeline.pdf").read_bytes(), filename="rag_pipeline.pdf")
    assert parsed["chunks"]
    for chunk in parsed["chunks"]:
        header = chunk.metadata["contextual_header"]
        assert header.startswith("[rag_pipeline.pdf")
        assert "page " in header
        assert chunk.page_content.startswith(header)
        assert chunk.metadata["raw_text"]
        assert not chunk.metadata["raw_text"].startswith("[")
        assert chunk.metadata["parent_id"]
        assert chunk.metadata["parent_text"]
        assert chunk.metadata["raw_text"] in chunk.metadata["parent_text"] or chunk.metadata["raw_text"][:40] in chunk.metadata["parent_text"]
    gold = "Each chunk stores a document_id, chunk_id, filename, page number, and raw text."
    assert any(gold in (chunk.metadata.get("raw_text") or "") or gold in chunk.page_content for chunk in parsed["chunks"])


def test_parent_context_deduplicates_shared_parents_and_keeps_flat_chunks():
    children = [
        {
            "document_id": "doc-1",
            "chunk_id": "c1",
            "filename": "policy.pdf",
            "text": "child one",
            "metadata": {"parent_id": "p1-0", "parent_text": "Parent section about notice periods.", "raw_text": "child one", "page": 1},
        },
        {
            "document_id": "doc-1",
            "chunk_id": "c2",
            "filename": "policy.pdf",
            "text": "child two",
            "metadata": {"parent_id": "p1-0", "parent_text": "Parent section about notice periods.", "raw_text": "child two", "page": 1},
        },
    ]
    expanded = expand_parent_context(children)
    assert len(expanded) == 1
    assert expanded[0]["text"] == "Parent section about notice periods."
    assert expanded[0]["child_text"] == "child one"

    flat = [
        {
            "document_id": "legacy",
            "chunk_id": "old",
            "filename": "legacy.pdf",
            "text": "Legacy flat chunk text.",
            "metadata": {"page": 2},
        }
    ]
    kept = expand_parent_context(flat)
    assert kept == flat
    assert kept[0]["text"] == "Legacy flat chunk text."


def test_table_aware_pdf_extraction_keeps_markdown_rows(tmp_path):
    build_hard_benchmark()
    pdf_path = HARD_DIR / "policy_table.pdf"
    parsed = process_pdf(pdf_path.read_bytes(), filename="policy_table.pdf")
    joined = "\n".join(chunk.page_content for chunk in parsed["chunks"])
    assert "| Contractor | 14 | days |" in joined
    assert "| Executive | 90 | days |" in joined

    import tempfile
    import os

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as handle:
        handle.write(pdf_path.read_bytes())
        temp_path = handle.name
    try:
        pages = extract_pdf_pages(temp_path)
    finally:
        os.remove(temp_path)
    assert "| Role | Notice | Unit |" in pages[0].page_content


def test_pdf_extraction_falls_back_to_pypdf(monkeypatch):
    from eval.build_corpus import SAMPLE_DIR, main as build_corpus

    if not any(SAMPLE_DIR.glob("*.pdf")):
        build_corpus()

    def boom(_path):
        raise RuntimeError("pdfplumber unavailable")

    monkeypatch.setattr("services.pdf_service._extract_pages_pdfplumber", boom)
    parsed = process_pdf((SAMPLE_DIR / "rag_pipeline.pdf").read_bytes(), filename="rag_pipeline.pdf")
    assert parsed["pages"]
    assert "document_id" in " ".join(page.page_content for page in parsed["pages"])


def test_search_persisted_uses_on_disk_index_and_invalidates(tmp_path, monkeypatch):
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path))
    embedder = LocalEmbeddings()
    chunks = [
        {
            "document_id": "doc-persist",
            "chunk_id": "c1",
            "filename": "faiss_indexing.pdf",
            "text": "FAISS IndexFlatIP ranks L2-normalized vectors.",
            "metadata": {"page": 1},
            "embedding": embedder.embed_query("FAISS IndexFlatIP ranks L2-normalized vectors."),
        },
        {
            "document_id": "doc-persist",
            "chunk_id": "c2",
            "filename": "faiss_indexing.pdf",
            "text": "CSV uploads require a header row and UTF-8 encoding.",
            "metadata": {"page": 2},
            "embedding": embedder.embed_query("CSV uploads require a header row and UTF-8 encoding."),
        },
    ]
    persist_document_index("doc-persist", chunks)
    assert index_matches_chunks("doc-persist", chunks)
    hits = search_persisted(["doc-persist"], embedder.embed_query("How does IndexFlatIP rank vectors?"), top_k=1)
    assert hits[0]["chunk_id"] == "c1"

    def fail_rebuild(*_args, **_kwargs):
        raise AssertionError("persisted search should not rebuild an in-memory index")

    monkeypatch.setattr("services.hybrid_retrieval.search_vectors", fail_rebuild)
    from services.hybrid_retrieval import rank_chunks

    monkeypatch.setenv("RETRIEVAL_MODE", "vector")
    ranked = rank_chunks(
        embedder.embed_query("How does IndexFlatIP rank vectors?"),
        chunks,
        top_k=1,
    )
    assert ranked[0]["chunk_id"] == "c1"

    clear_document_cache("doc-persist")
    index, loaded = load_document_index("doc-persist")
    assert index is None
    assert loaded == []
    assert search_persisted(["doc-persist"], embedder.embed_query("IndexFlatIP"), top_k=1) == []

    persist_document_index("doc-persist", chunks)
    stale = [{**chunks[0], "chunk_id": "replaced"}]
    assert not index_matches_chunks("doc-persist", stale)
    delete_document_index("doc-persist")


def test_load_document_embeddings_rebuilds_a_missing_index(tmp_path, monkeypatch):
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path))
    clear_document_cache("doc-rebuild")
    chunk = {
        "document_id": "doc-rebuild",
        "chunk_id": "c1",
        "filename": "notes.pdf",
        "text": "Persisted indexes are rebuilt when the FAISS file is missing.",
        "metadata": {"page": 1},
        "embedding": [0.2, 0.8],
    }
    monkeypatch.setattr(
        "services.retrieval_service.list_embedding_objects",
        lambda document_id: [{"Key": "embeddings/doc-rebuild/c1.json"}],
    )
    monkeypatch.setattr(
        "services.retrieval_service.get_object",
        lambda key: __import__("json").dumps(chunk).encode("utf-8"),
    )
    loaded = load_document_embeddings("doc-rebuild")
    assert loaded[0]["chunk_id"] == "c1"
    assert index_matches_chunks("doc-rebuild", loaded)
    clear_document_cache("doc-rebuild")
