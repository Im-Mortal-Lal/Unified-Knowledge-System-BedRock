"""Format retrieved chunks as source citations for the FastAPI chat response."""

from __future__ import annotations

from services.privacy_service import redact_sensitive_data


SNIPPET_CHARS = 280


def page_number(metadata: dict | None):
    metadata = metadata or {}
    for key in ("page_number", "page_label", "page"):
        value = metadata.get(key)
        if value is None or value == "":
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            return value
        # Older PyPDFLoader metadata used 0-based `page` without page_label.
        if key == "page" and "page_label" not in metadata and "page_number" not in metadata:
            return number + 1 if number >= 0 else number
        return number
    return None


def snippet_from_text(text: str, limit: int = SNIPPET_CHARS) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def format_citation(result: dict) -> dict:
    filename = redact_sensitive_data(result.get("filename") or "")
    metadata = result.get("metadata") or {}
    display = metadata.get("raw_text") or result.get("child_text") or result.get("text") or ""
    snippet = redact_sensitive_data(snippet_from_text(display))
    citation = {
        "document_id": result.get("document_id"),
        "chunk_id": result.get("chunk_id"),
        "filename": filename,
        "page": page_number(result.get("metadata")),
        "score": float(result.get("score") or 0.0),
        "snippet": snippet,
    }
    heading = (result.get("metadata") or {}).get("section_heading")
    if heading:
        citation["section_heading"] = redact_sensitive_data(str(heading))
    if result.get("citation_label"):
        citation["citation_label"] = result["citation_label"]
    if result.get("grade") is not None:
        citation["grade"] = result["grade"]
    return citation


def format_citations(results: list[dict]) -> list[dict]:
    return [format_citation(result) for result in results]
