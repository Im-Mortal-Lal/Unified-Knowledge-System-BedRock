"""Decide whether accumulated evidence covers the question.

Offline mode checks each sub-query against the evidence and looks for
cross-references such as "see Appendix C" or "page 500". LLM mode asks the
chat model whether anything is still missing, and falls back to the rules if
that call fails.
"""

from __future__ import annotations

import os
import re

from services.grading import _tokens
from services.privacy_service import redact_sensitive_data


_REF_RE = re.compile(
    r"\b(?:see|refer to|referenced in|as described in|defined in|listed in)\s+"
    r"((?:appendix|section|schedule|exhibit|annex)\s+[A-Za-z0-9][A-Za-z0-9.\-]*)"
    r"|\b((?:appendix|schedule|exhibit|annex)\s+[A-Za-z0-9]+)\b"
    r"|\b(section\s+\d+(?:\.\d+)*)\b"
    r"|\b(?:see|on|at)\s+page\s+(\d{1,4})\b"
    r"|\bpage\s+(\d{2,4})\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "what", "which", "who", "whom",
    "this", "that", "with", "from", "into", "about", "does", "did", "how",
    "why", "when", "where", "its", "their", "have", "has", "had", "not",
}


def _content_overlap(query: str, text: str) -> float:
    query_tokens = {token for token in _tokens(query) if token not in _STOPWORDS}
    if not query_tokens:
        return 0.0
    text_tokens = _tokens(text)
    return len(query_tokens & text_tokens) / len(query_tokens)


_POINTER_RE = re.compile(
    r"\b(?:see|refer to|referenced in|as described in|defined in|listed in)\b",
    re.IGNORECASE,
)


def resolve_coverage_backend() -> str:
    configured = os.getenv("COVERAGE_BACKEND", "auto").strip().lower()
    if configured in {"llm", "lexical"}:
        return configured
    if os.getenv("GRADE_BACKEND", "auto").strip().lower() == "lexical":
        return "lexical"
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "extractive":
        return "lexical"
    try:
        import boto3

        if boto3.Session().get_credentials() is None:
            return "lexical"
    except Exception:
        return "lexical"
    if os.getenv("LLM_BACKEND", "auto").strip().lower() == "bedrock":
        return "llm"
    return "lexical"


def extract_cross_references(text: str) -> list[str]:
    found = []
    for match in _REF_RE.finditer(text or ""):
        label = next((group for group in match.groups() if group), "")
        label = " ".join(label.split())
        if label.lower().startswith("page") or label.isdigit():
            label = f"page {label}" if label.isdigit() else label
        if label and label.lower() not in {item.lower() for item in found}:
            found.append(label)
    return found


def _chunk_covers_reference(chunk: dict, reference: str) -> bool:
    text = chunk.get("text") or ""
    heading = str((chunk.get("metadata") or {}).get("section_heading") or "")
    haystack = f"{heading} {text}".lower()
    needle = reference.lower()
    if needle not in haystack:
        return False
    # A sentence that only points elsewhere does not itself satisfy the reference.
    if _POINTER_RE.search(text) and needle in text.lower():
        leading = " ".join(text.split()[:6]).lower()
        return needle in leading or needle in heading.lower()
    return True


def pages_covered(chunks: list[dict]) -> list[int]:
    pages = []
    for chunk in chunks or []:
        metadata = chunk.get("metadata") or {}
        value = metadata.get("page_number", metadata.get("page"))
        try:
            page = int(value)
        except (TypeError, ValueError):
            continue
        if page not in pages:
            pages.append(page)
    return sorted(pages)


def assess_coverage_lexical(question: str, sub_queries: list[str], evidence: list[dict]) -> dict:
    queries = [query for query in (sub_queries or []) if query] or ([question] if question else [])
    missing = []
    if not evidence:
        missing = list(queries)
    else:
        for query in queries:
            covered = any(
                _content_overlap(query, chunk.get("text") or "") >= 0.12
                for chunk in evidence
            )
            # A single graded chunk already passed the relevance gate. Require
            # explicit coverage only when the question was split into aspects.
            if len(queries) > 1 and not covered:
                missing.append(query)
        references = []
        for chunk in evidence:
            for reference in extract_cross_references(chunk.get("text") or ""):
                if reference.lower() not in {item.lower() for item in references}:
                    references.append(reference)
        for reference in references:
            if not any(_chunk_covers_reference(chunk, reference) for chunk in evidence):
                missing.append(reference)
    follow_up = missing[0] if missing else ""
    return {
        "coverage_ok": not missing and bool(evidence),
        "missing_aspects": missing,
        "follow_up_query": follow_up,
        "pages_covered": pages_covered(evidence),
        "coverage_backend": "lexical",
    }


def assess_coverage(question: str, sub_queries: list[str], evidence: list[dict], llm=None) -> dict:
    lexical = assess_coverage_lexical(question, sub_queries, evidence)
    if resolve_coverage_backend() != "llm" or llm is None:
        return lexical
    catalog = "\n".join(
        f"- page {(chunk.get('metadata') or {}).get('page')}: {(chunk.get('text') or '')[:280]}"
        for chunk in evidence
    ) or "(no evidence yet)"
    prompt = (
        "Decide whether the evidence answers every part of the question, including "
        "cross-references such as appendices, schedules, sections, or page numbers.\n"
        "If it does, reply with SUFFICIENT.\n"
        "If not, reply with two lines:\nMISSING: <aspect or reference>\nQUERY: <follow-up search>\n\n"
        f"Question: {redact_sensitive_data(question)}\n"
        f"Sub-queries: {'; '.join(sub_queries or [])}\n"
        f"Evidence:\n{redact_sensitive_data(catalog)}"
    )
    try:
        response = llm.invoke([("human", prompt)])
        content = response.content if isinstance(response.content, str) else str(response.content)
        text = content.strip()
        if text.upper().startswith("SUFFICIENT"):
            return {
                **lexical,
                "coverage_ok": bool(evidence),
                "missing_aspects": [],
                "follow_up_query": "",
                "coverage_backend": "llm",
            }
        missing = ""
        follow = ""
        for line in text.splitlines():
            if line.lower().startswith("missing:"):
                missing = line.split(":", 1)[1].strip()
            elif line.lower().startswith("query:"):
                follow = line.split(":", 1)[1].strip()
        if missing or follow:
            return {
                "coverage_ok": False,
                "missing_aspects": [missing or follow],
                "follow_up_query": follow or missing,
                "pages_covered": pages_covered(evidence),
                "coverage_backend": "llm",
            }
    except Exception:
        pass
    return lexical
