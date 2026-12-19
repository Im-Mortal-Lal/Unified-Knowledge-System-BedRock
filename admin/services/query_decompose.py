"""Split a multi-part question into focused retrieval queries.

Simple questions stay as one query so a normal chat turn does not pay for
extra searches. DECOMPOSE_BACKEND=llm asks the chat model for 2-4 queries.
Rules, extractive mode, missing credentials, and model errors all use the
deterministic splitter.
"""

from __future__ import annotations

import os
import re


_CONJUNCTION_RE = re.compile(
    r"\s+(?:and|versus|vs\.?|compared with|compared to|as well as)\s+",
    re.IGNORECASE,
)
_QUESTION_BREAK_RE = re.compile(r"\?\s+(?=[A-Z])")
_COMPARE_RE = re.compile(r"\b(compare|comparison|difference|versus|vs\.?|both)\b", re.IGNORECASE)


def resolve_decompose_backend() -> str:
    configured = os.getenv("DECOMPOSE_BACKEND", "auto").strip().lower()
    if configured in {"llm", "rules"}:
        return configured
    rewrite = os.getenv("QUERY_REWRITE_BACKEND", "auto").strip().lower()
    if rewrite == "rules":
        return "rules"
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "extractive":
        return "rules"
    try:
        import boto3

        if boto3.Session().get_credentials() is None:
            return "rules"
    except Exception:
        return "rules"
    if rewrite == "llm" or os.getenv("LLM_BACKEND", "auto").strip().lower() == "bedrock":
        return "llm"
    return "rules"


def _clean(text: str) -> str:
    return " ".join((text or "").split()).strip(" ?.")


def decompose_rules(question: str) -> list[str]:
    question = _clean(question)
    if not question:
        return []
    parts = []
    for sentence in _QUESTION_BREAK_RE.split(question):
        sentence = _clean(sentence)
        if not sentence:
            continue
        pieces = [_clean(piece) for piece in _CONJUNCTION_RE.split(sentence)]
        pieces = [piece for piece in pieces if piece]
        # A short "and" inside one noun phrase is not a second question.
        if len(pieces) > 1 and (
            _COMPARE_RE.search(question) or all(len(piece.split()) >= 3 for piece in pieces)
        ):
            parts.extend(pieces)
        else:
            parts.append(sentence)
    unique = []
    for part in parts:
        if part.lower() not in {item.lower() for item in unique}:
            unique.append(part)
    if len(unique) <= 1:
        return [question]
    # Keep the original question so a split does not drop a shared constraint.
    if question.lower() not in {item.lower() for item in unique} and len(unique) < 4:
        unique.insert(0, question)
    return unique[:4]


def _model_text(response) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def decompose_with_backend(question: str, llm=None) -> tuple[list[str], str]:
    rules = decompose_rules(question)
    if resolve_decompose_backend() != "llm" or llm is None or len(rules) == 1:
        # A single-fact question stays one query even when the LLM is available.
        if len(rules) == 1:
            return rules, "rules"
    if resolve_decompose_backend() != "llm" or llm is None:
        return rules, "rules"
    prompt = (
        "Split the question into 2 to 4 focused search queries, one per line. "
        "If it asks for only one fact, return the question only.\n\n"
        f"Question: {question}"
    )
    try:
        lines = [_clean(line.lstrip("-").strip()) for line in _model_text(llm.invoke([("human", prompt)])).splitlines()]
        queries = []
        for line in lines:
            if line and line.lower() not in {item.lower() for item in queries}:
                queries.append(line)
        if len(queries) >= 2:
            return queries[:4], "llm"
        if len(queries) == 1:
            return queries, "llm"
    except Exception:
        pass
    return rules, "rules"
