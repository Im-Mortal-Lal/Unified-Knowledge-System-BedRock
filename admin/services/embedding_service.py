"""Embedding backends for document indexing and query vectors.

Production can keep using Amazon Bedrock Titan embeddings. Offline indexing,
pytest, and the 100-question retrieval eval use a deterministic local hasher
so those paths do not need paid API keys.
"""

from __future__ import annotations

import hashlib
import logging
import os
import random
import re
import time

import numpy as np


AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
LOCAL_EMBEDDING_DIM = int(os.getenv("LOCAL_EMBEDDING_DIM", "384"))
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_RATE_LIMIT_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "Throttling",
    "TooManyRequests",
}
logger = logging.getLogger(__name__)


class EmbeddingRateLimitError(RuntimeError):
    """Bedrock kept refusing embedding calls after the configured retries."""


def _aws_credentials_available() -> bool:
    try:
        import boto3

        credentials = boto3.Session().get_credentials()
        return credentials is not None
    except Exception:
        return False


def resolve_embedding_backend() -> str:
    configured = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
    if configured in {"local", "bedrock"}:
        return configured
    return "bedrock" if _aws_credentials_available() else "local"


class LocalEmbeddings:
    """Hashed bag-of-words + character trigrams. Same text always yields the same vector."""

    def __init__(self, dim: int = LOCAL_EMBEDDING_DIM):
        self.dim = dim

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        lowered = (text or "").lower()
        for token in _TOKEN_RE.findall(lowered):
            self._accumulate(vector, f"tok:{token}", 1.0)
            if len(token) > 4:
                self._accumulate(vector, f"stem:{token[:4]}", 0.35)
        compact = re.sub(r"\s+", " ", lowered)
        for index in range(max(0, len(compact) - 2)):
            self._accumulate(vector, f"tri:{compact[index:index + 3]}", 0.2)
        norm = float(np.linalg.norm(vector))
        if norm:
            vector /= norm
        return vector.astype(np.float32).tolist()

    def _accumulate(self, vector: np.ndarray, feature: str, weight: float) -> None:
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * weight


def bedrock_embed_max_retries() -> int:
    try:
        value = int(os.getenv("BEDROCK_EMBED_MAX_RETRIES", "5"))
    except ValueError:
        return 5
    return max(0, value)


def bedrock_embed_base_delay() -> float:
    try:
        value = float(os.getenv("BEDROCK_EMBED_BASE_DELAY", "0.5"))
    except ValueError:
        return 0.5
    return max(0.0, value)


def bedrock_embed_pace_seconds() -> float:
    """Pause between chunk calls so a multi-chunk PDF does not burst InvokeModel."""
    try:
        value = float(os.getenv("BEDROCK_EMBED_PACE_SECONDS", "0.2"))
    except ValueError:
        return 0.2
    return max(0.0, value)


def bedrock_embed_concurrency() -> int:
    """Titan embed is one InvokeModel per chunk. Parallel calls trip the quota."""
    try:
        value = int(os.getenv("BEDROCK_EMBED_CONCURRENCY", "1"))
    except ValueError:
        value = 1
    if value != 1:
        logger.info(
            "BEDROCK_EMBED_CONCURRENCY=%s is capped at 1 so PDF upload stays under the Bedrock quota",
            value,
        )
    return 1


def bedrock_retry_config():
    from botocore.config import Config

    attempts = max(bedrock_embed_max_retries() + 1, 4)
    return Config(
        retries={"mode": "adaptive", "max_attempts": attempts},
        connect_timeout=10,
        read_timeout=60,
    )


def build_bedrock_runtime_client():
    import boto3

    return boto3.client(
        "bedrock-runtime",
        region_name=os.getenv("AWS_REGION", AWS_REGION),
        config=bedrock_retry_config(),
    )


def _is_rate_limit(exc: BaseException) -> bool:
    code = ""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        error = response.get("Error") or {}
        if isinstance(error, dict):
            code = str(error.get("Code") or "")
    if {type(exc).__name__, code} & _RATE_LIMIT_CODES:
        return True
    text = str(exc)
    return (
        "ThrottlingException" in text
        or "TooManyRequestsException" in text
        or "Too many requests" in text
    )


def _backoff_delay(attempt: int) -> float:
    base_delay = bedrock_embed_base_delay()
    # attempt 0 is the first retry. Cap the wait so a long PDF cannot stall forever.
    delay = min(20.0, base_delay * (2 ** attempt))
    return delay + random.uniform(0, base_delay)


def _call_with_backoff(operation):
    """Retry one embedding call. Non-throttle errors propagate immediately."""
    max_retries = bedrock_embed_max_retries()
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return operation()
        except Exception as exc:
            if not _is_rate_limit(exc):
                raise
            last_error = exc
            if attempt >= max_retries:
                break
            delay = _backoff_delay(attempt)
            logger.warning(
                "Bedrock embedding throttled; retrying (attempt=%s, delay_seconds=%.2f)",
                attempt + 1,
                delay,
            )
            time.sleep(delay)
    raise EmbeddingRateLimitError(
        "Amazon Bedrock is rate limiting embedding requests. "
        "The request was retried and is still throttled. Wait a moment and try again."
    ) from last_error


class BedrockEmbeddingAdapter:
    def __init__(self, client=None):
        if client is None:
            from langchain_aws import BedrockEmbeddings

            client = BedrockEmbeddings(
                model_id=os.getenv("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v1"),
                region_name=os.getenv("AWS_REGION", AWS_REGION),
                client=build_bedrock_runtime_client(),
            )
        self._client = client

    def embed_query(self, text: str) -> list[float]:
        return _call_with_backoff(lambda: self._client.embed_query(text))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # One chunk at a time. Each call has its own backoff, and a short pause
        # between chunks keeps a PDF upload under the InvokeModel quota.
        bedrock_embed_concurrency()
        vectors = []
        pace = bedrock_embed_pace_seconds()
        for index, text in enumerate(texts):
            if index and pace > 0:
                time.sleep(pace)
            vectors.append(
                _call_with_backoff(lambda text=text: self._client.embed_documents([text])[0])
            )
        return vectors


_backend = None
_backend_name = None


def get_embeddings():
    global _backend, _backend_name
    name = resolve_embedding_backend()
    if _backend is None or _backend_name != name:
        _backend = LocalEmbeddings() if name == "local" else BedrockEmbeddingAdapter()
        _backend_name = name
    return _backend


def generate_embeddings(documents):
    texts = [document.page_content for document in documents]
    return get_embeddings().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    return get_embeddings().embed_query(text)
