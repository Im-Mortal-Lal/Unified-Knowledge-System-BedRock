from types import SimpleNamespace
from unittest.mock import Mock

from rag_graph.checkpointer import reset_checkpointer
from rag_graph.graph import reset_rag_graph, run_rag_graph
from services import chat_service


IRRELEVANT = {
    "document_id": "doc-1",
    "chunk_id": "noise",
    "filename": "noise.pdf",
    "score": 0.01,
    "text": "Bananas are yellow fruit.",
    "metadata": {"page": 1},
}
RELEVANT = {
    "document_id": "doc-1",
    "chunk_id": "chunk-1",
    "filename": "rag_pipeline.pdf",
    "score": 0.92,
    "text": "The rewrite loop is capped at two retries so a bad query cannot spin forever.",
    "metadata": {"page": 3, "page_number": 3},
}


def setup_function():
    reset_checkpointer()
    reset_rag_graph()


def test_graph_retrieves_grades_and_returns_citations(monkeypatch):
    monkeypatch.setattr(
        chat_service,
        "embeddings",
        SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0])),
    )
    monkeypatch.setattr(chat_service, "retrieve_documents", Mock(return_value=[RELEVANT]))
    monkeypatch.setattr(
        chat_service,
        "llm",
        SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="The rewrite loop is capped at two retries."))),
    )
    monkeypatch.setenv("LLM_BACKEND", "bedrock")

    result = run_rag_graph(
        question="What is the rewrite loop cap?",
        document_ids=["doc-1"],
        top_k=5,
        thread_id="thread-citations",
    )

    assert "two retries" in result["answer"]
    assert result["sources"][0]["chunk_id"] == "chunk-1"
    assert result["sources"][0]["page"] == 3
    assert result["citations"][0]["snippet"]
    assert result["graph_trace"]["nodes"] == [
        "contextualize_query",
        "retrieve",
        "rerank",
        "grade_documents",
        "generate",
    ]
    assert result["graph_trace"]["reranked_count"] == 1
    assert "retrieve" in result["graph_trace"]["timings_ms"]
    assert result["graph_trace"]["total_latency_ms"] >= 0
    assert result["graph_trace"]["rewrite_count"] == 0
    assert result["graph_trace"]["thread_id"] == "thread-citations"


def test_graph_rewrite_loop_runs_when_first_grade_fails(monkeypatch):
    monkeypatch.setattr(
        chat_service,
        "embeddings",
        SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0])),
    )
    retrieve = Mock(side_effect=[[IRRELEVANT], [RELEVANT]])
    monkeypatch.setattr(chat_service, "retrieve_documents", retrieve)
    monkeypatch.setattr(
        chat_service,
        "llm",
        SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="The rewrite loop is capped at two retries."))),
    )
    monkeypatch.setenv("LLM_BACKEND", "bedrock")
    monkeypatch.setenv("GRADE_BACKEND", "lexical")
    monkeypatch.setenv("GRADE_MIN_SCORE", "0.18")

    result = run_rag_graph(
        question="What is the rewrite loop cap?",
        document_ids=["doc-1"],
        max_rewrites=2,
        thread_id="thread-rewrite",
    )

    assert retrieve.call_count == 2
    assert result["graph_trace"]["rewrite_count"] == 1
    assert "rewrite_query" in result["graph_trace"]["nodes"]
    assert result["graph_trace"]["nodes"].count("retrieve") == 2
    assert result["sources"][0]["chunk_id"] == "chunk-1"


def test_graph_stops_after_max_rewrites_without_calling_the_model(monkeypatch):
    monkeypatch.setattr(
        chat_service,
        "embeddings",
        SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0])),
    )
    monkeypatch.setattr(chat_service, "retrieve_documents", Mock(return_value=[IRRELEVANT]))
    model = SimpleNamespace(invoke=Mock())
    monkeypatch.setattr(chat_service, "llm", model)

    result = run_rag_graph(
        question="What is the rewrite loop cap?",
        document_ids=["doc-1"],
        max_rewrites=2,
        thread_id="thread-exhausted",
    )

    assert result["sources"] == []
    assert "couldn't find relevant information" in result["answer"]
    assert result["graph_trace"]["rewrite_count"] == 2
    assert result["graph_trace"]["nodes"].count("rewrite_query") == 2
    model.invoke.assert_not_called()


def test_followup_history_changes_the_standalone_query(monkeypatch):
    captured = {}

    def fake_embed(text):
        captured["query"] = text
        return [1.0, 0.0]

    monkeypatch.setattr(chat_service, "embeddings", SimpleNamespace(embed_query=fake_embed))
    monkeypatch.setattr(chat_service, "retrieve_documents", Mock(return_value=[RELEVANT]))
    monkeypatch.setattr(
        chat_service,
        "llm",
        SimpleNamespace(invoke=Mock(return_value=SimpleNamespace(content="Two retries."))),
    )
    monkeypatch.setenv("LLM_BACKEND", "bedrock")

    result = run_rag_graph(
        question="What is its cap?",
        document_ids=["doc-1"],
        conversation_history=[
            {"role": "user", "content": "Explain the rewrite loop."},
            {"role": "assistant", "content": "It retries retrieval after a failed grade."},
        ],
        thread_id="thread-followup",
    )

    assert "rewrite loop" in captured["query"].lower()
    assert "rewrite loop" in result["graph_trace"]["standalone_query"].lower()
