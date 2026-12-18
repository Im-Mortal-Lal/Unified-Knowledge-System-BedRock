"""Bedrock embedding calls retry throttling instead of failing the upload."""

from fastapi.testclient import TestClient

from services.embedding_service import (
    BedrockEmbeddingAdapter,
    EmbeddingRateLimitError,
    LocalEmbeddings,
    bedrock_retry_config,
    build_bedrock_runtime_client,
)
from services.mongodb_service import reset_db_cache


class ThrottlingException(Exception):
    pass


class TooManyRequestsException(Exception):
    pass


class FlakyEmbeddings:
    def __init__(self, failures, error_factory):
        self.failures = failures
        self.error_factory = error_factory
        self.query_calls = 0
        self.document_calls = 0

    def embed_query(self, text):
        self.query_calls += 1
        if self.query_calls <= self.failures:
            raise self.error_factory()
        return [float(len(text)), 0.5]

    def embed_documents(self, texts):
        self.document_calls += 1
        if self.document_calls <= self.failures:
            raise self.error_factory()
        return [[float(len(text)), 0.25] for text in texts]


def _fast_retry(monkeypatch, retries="2", base_delay="0.4", pace="0"):
    monkeypatch.setenv("BEDROCK_EMBED_MAX_RETRIES", retries)
    monkeypatch.setenv("BEDROCK_EMBED_BASE_DELAY", base_delay)
    monkeypatch.setenv("BEDROCK_EMBED_PACE_SECONDS", pace)
    monkeypatch.setattr("services.embedding_service.random.uniform", lambda _start, _end: 0.0)
    sleeps = []
    monkeypatch.setattr("services.embedding_service.time.sleep", lambda delay: sleeps.append(delay))
    return sleeps


def test_embed_query_retries_throttling_then_succeeds(monkeypatch):
    sleeps = _fast_retry(monkeypatch)
    client = FlakyEmbeddings(2, lambda: ThrottlingException("Too many requests, please wait before trying again."))
    adapter = BedrockEmbeddingAdapter(client=client)

    assert adapter.embed_query("policy") == [6.0, 0.5]
    assert client.query_calls == 3
    assert sleeps == [0.4, 0.8]


def test_embed_documents_retries_each_chunk_and_paces_between_them(monkeypatch):
    sleeps = _fast_retry(monkeypatch, pace="0.2")
    client = FlakyEmbeddings(1, TooManyRequestsException)
    adapter = BedrockEmbeddingAdapter(client=client)

    vectors = adapter.embed_documents(["alpha", "beta"])

    assert vectors == [[5.0, 0.25], [4.0, 0.25]]
    assert client.document_calls == 3
    assert 0.4 in sleeps
    assert 0.2 in sleeps


def test_client_error_code_is_retried(monkeypatch):
    sleeps = _fast_retry(monkeypatch, retries="1", base_delay="0.25")

    class ClientError(Exception):
        def __init__(self):
            super().__init__("An error occurred (ThrottlingException) when calling the InvokeModel operation")
            self.response = {"Error": {"Code": "ThrottlingException", "Message": "Too many requests"}}

    client = FlakyEmbeddings(1, ClientError)
    adapter = BedrockEmbeddingAdapter(client=client)
    assert adapter.embed_query("chunk") == [5.0, 0.5]
    assert sleeps == [0.25]


def test_exhausted_retries_raise_a_rate_limit_error(monkeypatch):
    sleeps = _fast_retry(monkeypatch, retries="2")
    client = FlakyEmbeddings(9, ThrottlingException)
    adapter = BedrockEmbeddingAdapter(client=client)

    try:
        adapter.embed_documents(["only"])
    except EmbeddingRateLimitError as exc:
        message = str(exc)
    else:
        raise AssertionError("expected EmbeddingRateLimitError")

    assert "rate limiting" in message
    assert client.document_calls == 3
    assert sleeps == [0.4, 0.8]


def test_non_throttle_errors_are_not_retried(monkeypatch):
    _fast_retry(monkeypatch)
    client = FlakyEmbeddings(1, lambda: ValueError("model rejected the input"))
    adapter = BedrockEmbeddingAdapter(client=client)

    try:
        adapter.embed_query("bad")
    except ValueError as exc:
        assert "rejected" in str(exc)
    else:
        raise AssertionError("expected ValueError")
    assert client.query_calls == 1


def test_local_embeddings_do_not_sleep(monkeypatch):
    sleeps = _fast_retry(monkeypatch, pace="1")
    vectors = LocalEmbeddings(dim=16).embed_documents(["offline chunk", "another chunk"])
    assert len(vectors) == 2
    assert sleeps == []


def test_runtime_client_uses_adaptive_retry(monkeypatch):
    monkeypatch.setenv("BEDROCK_EMBED_MAX_RETRIES", "7")
    created = {}

    def fake_client(service_name, **kwargs):
        created["service_name"] = service_name
        created["config"] = kwargs["config"]
        return {"client": True}

    monkeypatch.setattr("boto3.client", fake_client)
    client = build_bedrock_runtime_client()
    config = bedrock_retry_config()

    assert client == {"client": True}
    assert created["service_name"] == "bedrock-runtime"
    assert created["config"].retries["mode"] == "adaptive"
    assert created["config"].retries["max_attempts"] == 8
    assert config.retries["mode"] == "adaptive"


def test_upload_returns_429_when_embedding_retries_are_exhausted(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("MONGO_BACKEND", "memory")
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    monkeypatch.setenv("JWT_SECRET_KEY", "pytest-signing-secret-with-more-than-32-bytes")
    monkeypatch.setenv("AUTH_JWT_SECRET", "pytest-signing-secret-with-more-than-32-bytes")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "storage"))
    reset_db_cache()

    import app as api

    def throttled(*_args, **_kwargs):
        raise EmbeddingRateLimitError(
            "Amazon Bedrock is rate limiting embedding requests. "
            "The request was retried and is still throttled. Wait a moment and try again."
        )

    monkeypatch.setattr(api, "process_document", throttled)
    client = TestClient(api.app, raise_server_exceptions=False)
    register = client.post(
        "/auth/register",
        json={"email": "throttle.tester@example.invalid", "password": "twelve-chars"},
    )
    assert register.status_code == 201
    headers = {
        "Authorization": f"Bearer {register.cookies.get('session')}",
        "X-CSRF-Token": register.json()["csrf_token"],
    }
    upload = client.post(
        "/documents",
        headers=headers,
        files={"file": ("notes.pdf", b"%PDF-1.4 synthetic", "application/pdf")},
    )
    assert upload.status_code == 429
    assert "rate limiting" in upload.json()["detail"]
