"""Expand retrieved child chunks to parent context for generation.

Legacy flat chunks have no parent_id and pass through unchanged. Shared parents
are kept once so the generator is not fed the same parent text twice.
"""

from __future__ import annotations


def expand_parent_context(chunks: list[dict]) -> list[dict]:
    expanded = []
    seen = set()
    for chunk in chunks or []:
        metadata = chunk.get("metadata") or {}
        parent_id = metadata.get("parent_id")
        parent_text = metadata.get("parent_text")
        if not parent_id or not parent_text:
            expanded.append(chunk)
            continue
        key = (chunk.get("document_id"), parent_id)
        if key in seen:
            continue
        seen.add(key)
        updated = dict(chunk)
        updated["child_text"] = metadata.get("raw_text") or chunk.get("text") or ""
        updated["text"] = parent_text
        expanded.append(updated)
    return expanded
