"""Lightweight section index built while a PDF is ingested.

Each entry stores a heading, the page range it covers, and a short keyword
summary. Retrieval uses the index as a coarse page signal. Documents ingested
before this index existed simply have no TOC file, and retrieval continues
without the boost.
"""

from __future__ import annotations

import json
import re

from services.privacy_service import redact_sensitive_data
from services.s3_service import get_object, upload_toc


_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:section|chapter|appendix|schedule|exhibit|annex|article)\s+[A-Z0-9][A-Z0-9.\-]*(?:\s+.{0,50})?"
    r"|(?:\d+(?:\.\d+){0,3})\s+[A-Z].{0,70}"
    r")$",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PAGE_LABEL_RE = re.compile(r"^page\s+\d+$", re.IGNORECASE)


def _page_number(metadata: dict | None, fallback: int) -> int:
    metadata = metadata or {}
    for key in ("page_number", "page", "page_label"):
        value = metadata.get(key)
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return fallback


def _heading_from_text(text: str) -> str | None:
    for raw in (text or "").splitlines():
        line = " ".join(raw.split())
        if not line or len(line) > 80 or _PAGE_LABEL_RE.match(line):
            continue
        if _HEADING_RE.match(line):
            return line
        # A short all-caps line is a heading.
        letters = [char for char in line if char.isalpha()]
        if letters and line.upper() == line and len(line) <= 70:
            return line
        # A short title line with no sentence punctuation, such as a running header.
        words = line.split()
        if (
            2 <= len(words) <= 10
            and len(line) <= 70
            and line[-1] not in ".?!:;"
            and not any(mark in line for mark in ".?!")
        ):
            return line
    return None


def _keywords(text: str, limit: int = 8) -> list[str]:
    counts: dict[str, int] = {}
    for token in _TOKEN_RE.findall((text or "").lower()):
        if len(token) <= 3:
            continue
        counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts, key=lambda token: (-counts[token], token))
    return ranked[:limit]


def build_toc(pages: list, chunks: list | None = None) -> list[dict]:
    """Build section rows from page text. Empty input returns an empty index."""
    sections = []
    current = None
    for index, page in enumerate(pages or [], start=1):
        text = getattr(page, "page_content", None)
        if text is None and isinstance(page, dict):
            text = page.get("text") or page.get("page_content") or ""
            metadata = page.get("metadata") or {}
        else:
            metadata = getattr(page, "metadata", None) or {}
        page_number = _page_number(metadata, index)
        heading = _heading_from_text(text or "")
        # A running header repeated on the next page continues the same section.
        if heading and current is not None and heading == current.get("heading"):
            current["page_end"] = page_number
            current["keywords"] = _keywords(" ".join(current.get("keywords") or []) + " " + (text or ""))
            if len(current.get("summary") or "") < 240:
                current["summary"] = redact_sensitive_data(
                    ((current.get("summary") or "") + " " + " ".join((text or "").split()))[:240]
                )
            continue
        if heading or current is None:
            if current is not None:
                sections.append(current)
            title = heading or f"Page {page_number}"
            current = {
                "heading": redact_sensitive_data(title),
                "page_start": page_number,
                "page_end": page_number,
                "summary": redact_sensitive_data(" ".join((text or "").split())[:240]),
                "keywords": _keywords(text or ""),
            }
        else:
            current["page_end"] = page_number
            current["keywords"] = _keywords(" ".join(current.get("keywords") or []) + " " + (text or ""))
            if len(current.get("summary") or "") < 240:
                current["summary"] = redact_sensitive_data(
                    ((current.get("summary") or "") + " " + " ".join((text or "").split()))[:240]
                )
    if current is not None:
        sections.append(current)

    headings_by_page = {}
    for section in sections:
        for page_number in range(int(section["page_start"]), int(section["page_end"]) + 1):
            headings_by_page[page_number] = section["heading"]
    for chunk in chunks or []:
        metadata = getattr(chunk, "metadata", None)
        if metadata is None and isinstance(chunk, dict):
            metadata = chunk.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            continue
        page_number = _page_number(metadata, 0)
        if page_number in headings_by_page:
            metadata["section_heading"] = headings_by_page[page_number]
    return sections


def save_toc(document_id: str, sections: list[dict]) -> None:
    upload_toc(document_id, {"document_id": document_id, "sections": sections})


def public_toc_sections(document_id: str) -> list[dict]:
    """Return heading and page range only. Missing TOC files become an empty list."""
    sections = []
    for section in load_toc(document_id):
        if not isinstance(section, dict):
            continue
        heading = section.get("heading")
        if not heading:
            continue
        sections.append(
            {
                "heading": heading,
                "page_start": section.get("page_start"),
                "page_end": section.get("page_end", section.get("page_start")),
            }
        )
    return sections


def load_toc(document_id: str) -> list[dict]:
    try:
        payload = json.loads(get_object(f"toc/{document_id}.json").decode("utf-8"))
    except Exception:
        return []
    sections = payload.get("sections") if isinstance(payload, dict) else None
    return sections if isinstance(sections, list) else []


def toc_hits_for_query(query: str, sections: list[dict]) -> list[dict]:
    query_tokens = {token for token in _TOKEN_RE.findall((query or "").lower()) if len(token) > 2}
    if not query_tokens or not sections:
        return []
    hits = []
    for section in sections:
        haystack = " ".join(
            [
                str(section.get("heading") or ""),
                str(section.get("summary") or ""),
                " ".join(section.get("keywords") or []),
            ]
        ).lower()
        section_tokens = set(_TOKEN_RE.findall(haystack))
        overlap = query_tokens & section_tokens
        if not overlap:
            continue
        hits.append(
            {
                "heading": section.get("heading"),
                "page_start": section.get("page_start"),
                "page_end": section.get("page_end"),
                "score": round(len(overlap) / len(query_tokens), 4),
            }
        )
    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:6]


def boost_chunks_with_toc(chunks: list[dict], hits: list[dict]) -> list[dict]:
    """Nudge chunks whose page falls inside a TOC hit. Order stays stable otherwise."""
    if not chunks or not hits:
        return chunks
    boosted = []
    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        page = _page_number(metadata, 0)
        boost = 0.0
        heading = metadata.get("section_heading")
        for hit in hits:
            start = int(hit.get("page_start") or 0)
            end = int(hit.get("page_end") or start)
            if start <= page <= end:
                boost = max(boost, float(hit.get("score") or 0.0))
                heading = heading or hit.get("heading")
        updated = dict(chunk)
        if heading:
            updated["metadata"] = {**metadata, "section_heading": heading}
        if boost:
            # Keep the retrieval score unchanged. The boost only changes order.
            updated["toc_boost"] = boost
        boosted.append(updated)
    boosted.sort(
        key=lambda item: (
            float(item.get("toc_boost") or 0.0),
            float(item.get("rrf_score") or item.get("score") or 0.0),
        ),
        reverse=True,
    )
    return boosted
