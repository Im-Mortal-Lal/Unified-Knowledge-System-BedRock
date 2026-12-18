from services.citation_service import format_citations
from services.query_context import contextualize_question, rewrite_search_query, should_retrieve


def test_citation_formatter_includes_page_snippet_and_legacy_fields():
    citations = format_citations(
        [
            {
                "document_id": "doc-1",
                "chunk_id": "chunk-9",
                "filename": "rag_pipeline.pdf",
                "score": 0.91,
                "text": "Each citation returns document_id, filename, page, chunk_id, score, and a short snippet.",
                "metadata": {"page": 4, "page_number": 4, "page_label": "4"},
            }
        ]
    )
    citation = citations[0]
    assert citation["document_id"] == "doc-1"
    assert citation["filename"] == "rag_pipeline.pdf"
    assert citation["page"] == 4
    assert citation["chunk_id"] == "chunk-9"
    assert citation["score"] == 0.91
    assert "short snippet" in citation["snippet"]


def test_followup_question_is_rewritten_with_prior_user_turn():
    history = [
        {"role": "user", "content": "Summarize the uploaded policy."},
        {"role": "assistant", "content": "It covers leave and exceptions."},
    ]
    standalone = contextualize_question("What are its exceptions?", history)
    assert "uploaded policy" in standalone
    assert "exceptions" in standalone


def test_standalone_question_is_left_unchanged_without_followup_markers():
    history = [{"role": "user", "content": "Summarize the uploaded policy."}]
    question = "How does FAISS IndexFlatIP rank normalized vectors in this project?"
    assert contextualize_question(question, history) == question


def test_small_talk_skips_retrieval_when_documents_are_selected():
    assert should_retrieve("thanks", ["doc-1"]) is False
    assert should_retrieve("What is the rewrite cap?", ["doc-1"]) is True


def test_rewrite_search_query_broadens_after_failed_grade():
    rewritten = rewrite_search_query(
        "chunk overlap default",
        "chunk overlap default",
        [],
        rewrite_count=1,
    )
    assert "chunk overlap default" in rewritten
    assert "specific names" in rewritten
