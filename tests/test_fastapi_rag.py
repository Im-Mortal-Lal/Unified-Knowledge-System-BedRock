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

    saved = client.get(f"/conversations/{payload['session_id']}", headers=headers)
    assert saved.status_code == 200, saved.text
    assistant_messages = [
        message for message in saved.json()["messages"] if message.get("role") == "assistant"
    ]
    assert assistant_messages
    assert assistant_messages[0]["graph_trace"]["nodes"][0] == "contextualize_query"
    assert "generate" in assistant_messages[0]["graph_trace"]["nodes"]
    assert assistant_messages[0]["sources"]


def test_saved_conversation_without_graph_trace_still_loads(monkeypatch, tmp_path):
    client, _api = _client(monkeypatch, tmp_path)
    headers, _token = _auth_headers(client)
    created = client.post("/conversations", headers=headers)
    assert created.status_code == 200, created.text
    conversation_id = created.json()["session_id"]

    from services.auth_service import UserContext
    from services.conversation_service import add_exchange, get_conversation
    from services.mongodb_service import get_conversations_collection

    # Reconstruct the signed-in user from the conversation owner fields.
    stored = get_conversations_collection().find_one({"session_id": conversation_id})
    user = UserContext(
        user_id=stored["owner_id"],
        organization_id=stored["organization_id"],
        email="rag.tester@example.invalid",
    )
    add_exchange(conversation_id, "Older question", "Older answer", user, sources=[])
    loaded = get_conversation(conversation_id, user)
    assistant = next(message for message in loaded["messages"] if message["role"] == "assistant")
    assert "graph_trace" not in assistant

    response = client.get(f"/conversations/{conversation_id}", headers=headers)
    assert response.status_code == 200, response.text
    messages = response.json()["messages"]
    assert messages[-1]["content"] == "Older answer"
    assert "graph_trace" not in messages[-1]


def test_document_list_exposes_toc_and_legacy_documents_return_empty_sections(monkeypatch, tmp_path):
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

    listed = client.get("/documents", headers=headers)
    assert listed.status_code == 200, listed.text
    documents = listed.json()["documents"]
    uploaded = next(item for item in documents if item["document_id"] == document_id)
    assert uploaded["sections"]
    assert uploaded["sections"][0]["heading"]
    assert uploaded["sections"][0]["page_start"] == 1
    assert "summary" not in uploaded["sections"][0]

    from services.document_access_service import _collection

    legacy_id = "legacy-doc-without-toc"
    owner = _collection().find_one({"document_id": document_id})
    _collection().insert_one(
        {
            "document_id": legacy_id,
            "filename": "legacy.pdf",
            "file_type": "pdf",
            "storage_key": f"documents/{legacy_id}.pdf",
            "owner_id": owner["owner_id"],
            "organization_id": owner["organization_id"],
            "pages": 2,
            "chunks": 2,
        }
    )
    listed = client.get("/documents", headers=headers)
    legacy = next(item for item in listed.json()["documents"] if item["document_id"] == legacy_id)
    assert legacy["sections"] == []
