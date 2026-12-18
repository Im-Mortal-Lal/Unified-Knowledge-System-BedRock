"""Turn follow-up questions into standalone retrieval queries.

The LangGraph contextualize_query node uses this before FAISS search. History
comes from MongoDB Atlas in production or the in-memory fallback in tests.
"""

from __future__ import annotations

import re


_FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|those|these|the same|"
    r"what about|how about|those exceptions|the exceptions)\b",
    re.IGNORECASE,
)
_SKIP_RETRIEVAL_RE = re.compile(
    r"^\s*(thanks|thank you|ok|okay|cool|got it|hello|hi|hey)\s*[.!]?\s*$",
    re.IGNORECASE,
)


def is_followup(question: str) -> bool:
    text = (question or "").strip()
    if not text:
        return False
    if _FOLLOWUP_RE.search(text):
        return True
    return len(text.split()) <= 6


def should_retrieve(question: str, document_ids: list[str] | None) -> bool:
    if not document_ids:
        return False
    return not bool(_SKIP_RETRIEVAL_RE.match(question or ""))


def recent_user_turns(history: list[dict] | None, limit: int = 2) -> list[str]:
    turns = []
    for message in history or []:
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            turns.append(message["content"].strip())
    return [turn for turn in turns if turn][-limit:]


def contextualize_question(question: str, history: list[dict] | None) -> str:
    """Rewrite a follow-up into a standalone search query using prior user turns."""
    question = (question or "").strip()
    prior = recent_user_turns(history)
    if not prior or not is_followup(question):
        return question
    # Keep the latest user turn so pronouns such as "its" resolve before retrieval.
    return f"{prior[-1]} {question}".strip()


def rewrite_search_query(
    original_question: str,
    current_query: str,
    history: list[dict] | None,
    rewrite_count: int,
) -> str:
    """Broaden a query after retrieved chunks fail the relevance grade."""
    parts = [original_question.strip(), current_query.strip()]
    prior = recent_user_turns(history, limit=1)
    if prior:
        parts.append(prior[-1])
    if rewrite_count >= 1:
        parts.append("specific names numbers steps definitions")
    rewritten = " ".join(part for part in parts if part)
    return " ".join(rewritten.split())
