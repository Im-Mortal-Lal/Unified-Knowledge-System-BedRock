import os
from io import BytesIO

from fastapi.testclient import TestClient

from eval.build_corpus import SAMPLE_DIR, main as build_corpus
from services.mongodb_service import reset_db_cache


def _client(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("MONGO_BACKEND", "memory")
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("LLM_BACKEND", "extractive")
    monkeypatch.setenv("GRADE_BACKEND", "lexical")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("FAISS_INDEX_DIR", str(tmp_path / "faiss"))
    monkeypatch.setenv("JWT_SECRET_KEY", "pytest-signing-secret-with-more-than-32-bytes")
    monkeypatch.setenv("AUTH_JWT_SECRET", "pytest-signing-secret-with-more-than-32-bytes")
    reset_db_cache()

    # Import after env is set so storage backends resolve to the local fallbacks.
    import importlib
    import services.s3_service as s3_service
    import services.mongodb_service as mongodb_service
    import app as api

    importlib.reload(s3_service)
    importlib.reload(mongodb_service)
    reset_db_cache()
    from services.retrieval_service import clear_document_cache

    clear_document_cache()
    return TestClient(api.app, raise_server_exceptions=False), api


def _auth_headers(client):
    register = client.post(
        "/auth/register",
        json={"email": "rag.tester@example.invalid", "password": "twelve-chars"},
    )
    assert register.status_code == 201
    token = register.cookies.get("session")
    csrf = register.json()["csrf_token"]
    return {"Authorization": f"Bearer {token}", "X-CSRF-Token": csrf}, token


def test_health_check_still_works(monkeypatch, tmp_path):
    client, _api = _client(monkeypatch, tmp_path)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["service"] == "PDF RAG Backend"


def test_upload_chat_returns_citations_and_graph_trace(monkeypatch, tmp_path):
    if not any(SAMPLE_DIR.glob("*.pdf")):
        build_corpus()
    client, _api = _client(monkeypatch, tmp_path)
    headers, _token = _auth_headers(client)
    pdf_bytes = (SAMPLE_DIR / "rag_pipeline.pdf").read_bytes()
    upload = client.post(
        "/documents",
        headers=headers,
        files={"file": ("rag_pipeline.pdf", BytesIO(pdf_bytes), "application/pdf")},
    )
    assert upload.status_code == 200, upload.text
    document_id = upload.json()["data"]["document_id"]

    chat = client.post(
        "/chat",
        headers=headers,
        json={
            "question": "What default chunk overlap does recursive chunking use?",
            "document_ids": [document_id],
            "use_documents": True,
        },
    )
    assert chat.status_code == 200, chat.text
    payload = chat.json()
    assert payload["answer"]
    assert payload["session_id"]
    assert payload["conversation_id"] == payload["session_id"]
    assert payload["sources"]
    source = payload["sources"][0]
    assert source["document_id"] == document_id
    assert source["filename"] == "rag_pipeline.pdf"
    assert source["chunk_id"]
    assert "score" in source
    assert source.get("snippet")
    assert payload["graph_trace"]["nodes"][0] == "contextualize_query"
    assert "generate" in payload["graph_trace"]["nodes"]

    follow = client.post(
        "/chat",
        headers=headers,
        json={
            "question": "What is its default window?",
            "document_ids": [document_id],
            "use_documents": True,
            "session_id": payload["session_id"],
        },
    )
    assert follow.status_code == 200, follow.text
    assert "chunk" in follow.json()["graph_trace"]["standalone_query"].lower() or follow.json()["answer"]
