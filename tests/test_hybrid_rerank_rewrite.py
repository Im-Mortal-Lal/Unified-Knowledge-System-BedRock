import numpy as np
from types import SimpleNamespace
from unittest.mock import Mock

from rag_graph.checkpointer import reset_checkpointer
from rag_graph.graph import reset_rag_graph, run_rag_graph
from services import chat_service
from services.embedding_service import LocalEmbeddings
from services.hybrid_retrieval import rank_chunks
from services.query_context import contextualize_question
from services.rerank import lexical_rerank, llm_rerank


def setup_function():
    reset_checkpointer()
    reset_rag_graph()


def _chunks():
    embedder = LocalEmbeddings()
    specs = [
        ("c-faiss", "FAISS IndexFlatIP ranks L2-normalized vectors for cosine search."),
        ("c-csv", "CSV uploads require a UTF-8 header row before any embedding call."),
        ("c-mongo", "MongoDB Atlas records document ownership with owner_id and organization_id."),
    ]
    chunks = []
    for chunk_id, text in specs:
        chunks.append(
            {
                "document_id": "doc-1",
                "chunk_id": chunk_id,
                "filename": "notes.pdf",
                "text": text,
                "metadata": {"page": 1},
                "embedding": np.asarray(embedder.embed_query(text), dtype=np.float32),
            }
        )
    return embedder, chunks


def test_complete_question_is_not_prefixed_with_the_previous_turn():
    history = [
        {"role": "user", "content": "What is the default chunk window?"},
        {"role": "assistant", "content": "The window is 1000 characters."},
        {"role": "user", "content": "What is its overlap?"},
    ]
    assert contextualize_question("What is the default chunk window?", history) == "What is the default chunk window?"


def test_pronoun_followup_still_uses_the_prior_user_turn():
    history = [{"role": "user", "content": "What is the default chunk window?"}]
    standalone = contextualize_question("What is its overlap?", history)
    assert "default chunk window" in standalone.lower()
    assert "overlap" in standalone.lower()


def test_hybrid_rrf_prefers_the_keyword_and_vector_match(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "hybrid")
    monkeypatch.setenv("RRF_K", "60")
    embedder, chunks = _chunks()
    query = "How does IndexFlatIP rank normalized vectors?"
    ranked = rank_chunks(embedder.embed_query(query), chunks, top_k=2, query_text=query)
    assert ranked[0]["chunk_id"] == "c-faiss"
    assert "rrf_score" in ranked[0]
    assert ranked[0]["retrieval_mode"] == "hybrid"


def test_bm25_mode_finds_a_rare_token_without_using_the_vector(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "bm25")
    _embedder, chunks = _chunks()
    ranked = rank_chunks(np.zeros(8, dtype=np.float32), chunks, top_k=1, query_text="organization_id ownership")
    assert ranked[0]["chunk_id"] == "c-mongo"
    assert ranked[0]["bm25_score"] > 0


def test_vector_mode_ignores_lexical_only_overlap(monkeypatch):
    monkeypatch.setenv("RETRIEVAL_MODE", "vector")
    embedder, chunks = _chunks()
    query = "FAISS IndexFlatIP ranks L2-normalized vectors for cosine search."
    ranked = rank_chunks(embedder.embed_query(query), chunks, top_k=1, query_text="organization_id")
    assert ranked[0]["chunk_id"] == "c-faiss"
    assert "rrf_score" not in ranked[0]


def test_lexical_reranker_promotes_exact_phrase_coverage():
    chunks = [
        {"chunk_id": "weak", "text": "Bananas are yellow fruit.", "score": 0.9, "vector_score": 0.9},
        {
            "chunk_id": "strong",
            "text": "The rewrite loop is capped at two retries.",
            "score": 0.2,
            "vector_score": 0.2,
        },
    ]
    ranked = lexical_rerank("What is the rewrite loop cap?", chunks, top_k=2)
    assert ranked[0]["chunk_id"] == "strong"
    assert ranked[0]["rerank_backend"] == "lexical"
    assert ranked[0]["score"] == 0.2


def test_llm_reranker_uses_model_order_and_falls_back_on_error():
    chunks = [
        {"chunk_id": "a", "text": "alpha passage", "score": 0.4},
        {"chunk_id": "b", "text": "beta passage", "score": 0.8},
    ]
    llm = SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="b\na")))
    ranked = llm_rerank("beta", chunks, llm, top_k=2)
    assert [item["chunk_id"] for item in ranked] == ["b", "a"]
    assert ranked[0]["rerank_backend"] == "llm"

    llm.invoke.side_effect = RuntimeError("offline")
    fallback = llm_rerank("beta passage", chunks, llm, top_k=1)
    assert fallback[0]["rerank_backend"] == "lexical"


def test_graph_trace_includes_rerank_and_timings(monkeypatch):
    monkeypatch.setenv("QUERY_REWRITE_BACKEND", "rules")
    monkeypatch.setenv("RERANK_BACKEND", "lexical")
    monkeypatch.setenv("LLM_BACKEND", "bedrock")
    monkeypatch.setattr(chat_service, "embeddings", SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0])))
    monkeypatch.setattr(
        chat_service,
        "retrieve_documents",
        Mock(return_value=[{
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "notes.pdf",
            "score": 0.9,
            "text": "Hybrid search fuses FAISS and BM25.",
            "metadata": {"page": 2, "page_number": 2},
        }]),
    )
    monkeypatch.setattr(
        chat_service,
        "llm",
        SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="Hybrid search fuses FAISS and BM25."))),
    )
    result = run_rag_graph("How does hybrid search work?", ["doc-1"], thread_id="trace-1")
    trace = result["graph_trace"]
    assert trace["nodes"] == ["contextualize_query", "retrieve", "rerank", "grade_documents", "generate"]
    assert trace["reranked_count"] == 1
    assert set(trace["timings_ms"]) >= {"retrieve", "rerank", "generate"}
    assert trace["total_latency_ms"] == round(sum(trace["timings_ms"].values()), 3)
    assert trace["stage_timings"][0]["node"] == "contextualize_query"


def test_llm_contextualizer_and_rewriter_fall_back_to_rules(monkeypatch):
    monkeypatch.setenv("QUERY_REWRITE_BACKEND", "llm")
    monkeypatch.setenv("RERANK_BACKEND", "lexical")
    monkeypatch.setenv("GRADE_BACKEND", "lexical")
    monkeypatch.setenv("LLM_BACKEND", "bedrock")
    calls = []

    def invoke(messages):
        calls.append(messages[0][1])
        if len(calls) == 1:
            raise RuntimeError("contextualize failed")
        if "previous document search missed" in messages[0][1].lower() or "Previous query" in messages[0][1]:
            raise RuntimeError("rewrite failed")
        return SimpleNamespace(content="The rewrite loop is capped at two retries.")

    monkeypatch.setattr(chat_service, "embeddings", SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0])))
    retrieve = Mock(side_effect=[
        [{"document_id": "doc-1", "chunk_id": "noise", "filename": "n.pdf", "score": 0.01,
          "text": "Bananas are yellow fruit.", "metadata": {"page": 1}}],
        [{"document_id": "doc-1", "chunk_id": "chunk-1", "filename": "rag.pdf", "score": 0.95,
          "text": "The rewrite loop is capped at two retries so a bad query cannot spin forever.",
          "metadata": {"page": 3, "page_number": 3}}],
    ])
    monkeypatch.setattr(chat_service, "retrieve_documents", retrieve)
    monkeypatch.setattr(chat_service, "llm", SimpleNamespace(invoke=invoke))

    result = run_rag_graph(
        "What is its cap?",
        ["doc-1"],
        conversation_history=[{"role": "user", "content": "Explain the rewrite loop."}],
        max_rewrites=2,
        thread_id="rewrite-fallback",
    )
    assert "rewrite loop" in result["graph_trace"]["standalone_query"].lower()
    assert result["graph_trace"]["rewrite_count"] == 1
    assert result["sources"][0]["chunk_id"] == "chunk-1"


def test_llm_contextualizer_uses_model_text_when_it_succeeds(monkeypatch):
    monkeypatch.setenv("QUERY_REWRITE_BACKEND", "llm")
    monkeypatch.setenv("RERANK_BACKEND", "llm")
    monkeypatch.setenv("LLM_BACKEND", "bedrock")
    monkeypatch.setattr(chat_service, "embeddings", SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0])))
    monkeypatch.setattr(
        chat_service,
        "retrieve_documents",
        Mock(return_value=[{
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "notes.pdf",
            "score": 0.88,
            "text": "FAISS indexes are persisted per document.",
            "metadata": {"page": 1, "page_number": 1},
        }]),
    )

    def invoke(messages):
        prompt = messages[0][1]
        if "standalone search query" in prompt:
            return SimpleNamespace(content="Where are FAISS indexes persisted?")
        if "chunk ids only" in prompt:
            return SimpleNamespace(content="chunk-1")
        return SimpleNamespace(content="FAISS indexes are persisted per document.")

    monkeypatch.setattr(chat_service, "llm", SimpleNamespace(invoke=invoke))
    result = run_rag_graph(
        "Where are they stored?",
        ["doc-1"],
        conversation_history=[{"role": "user", "content": "Tell me about FAISS indexes."}],
        thread_id="llm-rewrite",
    )
    assert result["graph_trace"]["standalone_query"] == "Where are FAISS indexes persisted?"
    assert result["graph_trace"]["query_rewrite_backend"] == "llm"
    assert result["graph_trace"]["rerank_backend"] == "llm"
    assert "persisted" in result["answer"].lower()
