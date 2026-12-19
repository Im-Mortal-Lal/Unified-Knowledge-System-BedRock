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
    # Very short fragments such as "and the overlap?" still need the prior turn.
    # A complete question of a few words is left alone so it is not prefixed
    # with the previous question.
    return len(text.split()) <= 3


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
    previous = prior[-1]
    # Repeating the same short question is not a follow-up, and a question that
    # already names the earlier topic should not be prefixed again.
    if previous.lower() == question.lower() or previous.lower() in question.lower():
        return question
    # Keep the latest user turn so pronouns such as "its" resolve before retrieval.
    return f"{previous} {question}".strip()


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


def resolve_query_rewrite_backend() -> str:
    """`rules` is the offline path. `llm` is used only when a chat model can run."""
    import os

    configured = os.getenv("QUERY_REWRITE_BACKEND", "auto").strip().lower()
    if configured in {"llm", "rules"}:
        return configured
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "extractive":
        return "rules"
    try:
        import boto3

        if boto3.Session().get_credentials() is None:
            return "rules"
    except Exception:
        return "rules"
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "bedrock":
        return "llm"
    return "rules"


def _model_text(response) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return " ".join(content.split())
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return " ".join(" ".join(parts).split())
    return ""


def contextualize_with_backend(question: str, history: list[dict] | None, llm=None) -> tuple[str, str]:
    """Return (standalone_query, backend_name). LLM errors fall back to rules."""
    rules_query = contextualize_question(question, history)
    if resolve_query_rewrite_backend() != "llm" or llm is None or not history:
        return rules_query, "rules"
    transcript = "\n".join(
        f"{message.get('role')}: {message.get('content')}"
        for message in history
        if message.get("role") in {"user", "assistant"} and isinstance(message.get("content"), str)
    )
    prompt = (
        "Turn the latest user question into one standalone search query. "
        "Use the history only to resolve references. Reply with the query only.\n\n"
        f"History:\n{transcript}\n\nQuestion: {question}"
    )
    try:
        rewritten = _model_text(llm.invoke([("human", prompt)]))
        if rewritten:
            return rewritten, "llm"
    except Exception:
        pass
    return rules_query, "rules"


def rewrite_with_backend(
    original_question: str,
    current_query: str,
    history: list[dict] | None,
    rewrite_count: int,
    llm=None,
) -> tuple[str, str]:
    rules_query = rewrite_search_query(original_question, current_query, history, rewrite_count)
    if resolve_query_rewrite_backend() != "llm" or llm is None:
        return rules_query, "rules"
    prompt = (
        "The previous document search missed. Rewrite the search query so it is "
        "more specific and still faithful to the user's question. Reply with the query only.\n\n"
        f"Original question: {original_question}\n"
        f"Previous query: {current_query}\n"
        f"Attempt: {rewrite_count}"
    )
    try:
        rewritten = _model_text(llm.invoke([("human", prompt)]))
        if rewritten:
            return rewritten, "llm"
    except Exception:
        pass
    return rules_query, "rules"
