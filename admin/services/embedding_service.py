"""Embedding backends for document indexing and query vectors.

Production can keep using Amazon Bedrock Titan embeddings. Offline indexing,
pytest, and the 100-question retrieval eval use a deterministic local hasher
so those paths do not need paid API keys.
"""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np


AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
LOCAL_EMBEDDING_DIM = int(os.getenv("LOCAL_EMBEDDING_DIM", "384"))
_TOKEN_RE = re.compile(r"[a-z0-9]+")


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


class BedrockEmbeddingAdapter:
    def __init__(self):
        from langchain_aws import BedrockEmbeddings

        self._client = BedrockEmbeddings(
            model_id=os.getenv("EMBEDDING_MODEL_ID", "amazon.titan-embed-text-v1"),
            region_name=AWS_REGION,
        )

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)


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
