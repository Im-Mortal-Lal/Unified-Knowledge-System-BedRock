"""Multi-page retrieval: distant pages, diversity, TOC, and cross-reference hops."""

import numpy as np

from rag_graph.checkpointer import reset_checkpointer
from rag_graph.graph import reset_rag_graph, run_rag_graph
from services.coverage import assess_coverage_lexical
from services.diversity import diversify_chunks
from services.embedding_service import LocalEmbeddings
from services.pdf_service import process_pdf
from services.toc_index import boost_chunks_with_toc, build_toc, load_toc, save_toc, toc_hits_for_query
from services import chat_service


def setup_function():
    reset_checkpointer()
    reset_rag_graph()


def _chunk(chunk_id, page, text, embedder):
    return {
        "document_id": "manual",
        "chunk_id": chunk_id,
        "filename": "manual.pdf",
        "text": text,
        "metadata": {"page": page, "page_number": page, "section_heading": text.split(".")[0][:40]},
        "embedding": np.asarray(embedder.embed_query(text), dtype=np.float32),
    }


def test_coverage_requires_each_sub_query_not_just_a_high_score():
    evidence = [
        {
            "text": "The contractor notice period is 14 days.",
            "score": 0.91,
            "metadata": {"page": 100},
        }
    ]
    coverage = assess_coverage_lexical(
        "What are the contractor notice period and the executive severance multiple?",
        [
            "What are the contractor notice period and the executive severance multiple?",
            "the contractor notice period",
            "the executive severance multiple",
        ],
        evidence,
    )
    assert coverage["coverage_ok"] is False
    assert any("severance" in aspect for aspect in coverage["missing_aspects"])


def test_page_cap_keeps_distant_pages_in_the_shortlist(monkeypatch):
    monkeypatch.setenv("MAX_CHUNKS_PER_PAGE", "2")
    crowded = [
        {"chunk_id": f"p10-{index}", "text": "retention policy overview " * 4, "metadata": {"page": 10}, "score": 0.9}
        for index in range(6)
    ]
    crowded.extend(
        [
            {"chunk_id": "p100", "text": "contractor notice period is 14 days", "metadata": {"page": 100}, "score": 0.4},
            {"chunk_id": "p500", "text": "executive severance multiple is 2.5", "metadata": {"page": 500}, "score": 0.3},
        ]
    )
    kept = diversify_chunks(crowded, top_k=5)
    pages = [chunk["metadata"]["page"] for chunk in kept]
    assert pages.count(10) <= 2
    assert 100 in pages
    assert 500 in pages


def test_toc_index_is_saved_and_missing_toc_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path))
    pages = [
        type("Page", (), {"page_content": "APPENDIX C\nContractor retention lasts 17 days.", "metadata": {"page": 500}})(),
        type("Page", (), {"page_content": "SECTION 4.2\nNotice period rules.", "metadata": {"page": 100}})(),
    ]
    toc = build_toc(pages)
    assert any("APPENDIX C" in (section.get("heading") or "") for section in toc)
    save_toc("doc-toc", toc)
    loaded = load_toc("doc-toc")
    assert loaded[0]["page_start"] == 500
    hits = toc_hits_for_query("contractor retention appendix", loaded)
    assert hits
    assert load_toc("legacy-doc") == []
    chunks = [{"chunk_id": "c1", "text": "Contractor retention lasts 17 days.", "score": 0.2, "metadata": {"page": 500}}]
    boosted = boost_chunks_with_toc(chunks, hits)
    assert boosted[0]["chunk_id"] == "c1"


def test_pdf_ingestion_attaches_section_headings():
    from eval.build_corpus import SAMPLE_DIR, main as build_corpus

    if not any(SAMPLE_DIR.glob("*.pdf")):
        build_corpus()
    parsed = process_pdf((SAMPLE_DIR / "rag_pipeline.pdf").read_bytes())
    assert parsed["toc"]
    assert any("Retrieval Pipeline" in (section.get("heading") or "") for section in parsed["toc"])
    assert len(parsed["toc"]) == 1
    assert parsed["chunks"][0].metadata.get("section_heading")


def _install_corpus(monkeypatch, chunks):
    monkeypatch.setattr(chat_service, "embeddings", LocalEmbeddings())
    monkeypatch.setattr(
        "services.retrieval_service.load_document_embeddings",
        lambda document_id: chunks,
    )
    from services.retrieval_service import clear_document_cache

    clear_document_cache()


def test_scattered_pages_survive_when_page_10_would_fill_top_k(monkeypatch):
    monkeypatch.setenv("MAX_CHUNKS_PER_PAGE", "2")
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    monkeypatch.setenv("LLM_BACKEND", "extractive")
    monkeypatch.setenv("GRADE_BACKEND", "lexical")
    embedder = LocalEmbeddings()
    chunks = [
        _chunk(
            f"p10-{index}",
            10,
            "Retention policy overview. Retention policy overview for the handbook.",
            embedder,
        )
        for index in range(6)
    ]
    chunks.append(_chunk("p100", 100, "The contractor notice period is 14 days.", embedder))
    chunks.append(_chunk("p500", 500, "The executive severance multiple is 2.5.", embedder))
    _install_corpus(monkeypatch, chunks)

    result = run_rag_graph(
        "What are the contractor notice period and the executive severance multiple?",
        ["manual"],
        top_k=5,
        thread_id="scattered-pages",
    )
    pages = {source.get("page") for source in result["sources"]}
    assert 100 in pages
    assert 500 in pages
    assert "14 days" in result["answer"]
    assert "2.5" in result["answer"]
    assert len(result["graph_trace"]["sub_queries"]) >= 2
    assert 100 in result["graph_trace"]["pages_covered"]
    assert 500 in result["graph_trace"]["pages_covered"]


def test_cross_reference_hop_accumulates_the_appendix_page(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    monkeypatch.setenv("LLM_BACKEND", "extractive")
    monkeypatch.setenv("GRADE_BACKEND", "lexical")
    monkeypatch.setenv("MAX_QUERY_REWRITES", "2")
    embedder = LocalEmbeddings()
    chunks = [
        _chunk(
            "p10",
            10,
            "The retention exception is listed in Appendix C. See Appendix C.",
            embedder,
        ),
        _chunk(
            "p40",
            40,
            "Cafeteria hours and visitor badges are handled by reception.",
            embedder,
        ),
        _chunk(
            "p500",
            500,
            "Appendix C. Contractors remain covered for 17 days after notice.",
            embedder,
        ),
    ]
    _install_corpus(monkeypatch, chunks)

    result = run_rag_graph(
        "What is the retention exception?",
        ["manual"],
        top_k=3,
        thread_id="cross-ref",
    )
    pages = {source.get("page") for source in result["sources"]}
    assert 10 in pages
    assert 500 in pages
    assert result["graph_trace"]["hop_count"] >= 1
    assert "rewrite_query" in result["graph_trace"]["nodes"]
    assert "17 days" in result["answer"]
    assert result["graph_trace"]["nodes"].count("retrieve") >= 2
