import os
import tempfile
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_settings():
    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
    if chunk_size < 50 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_SIZE must be >= 50 and CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    return chunk_size, chunk_overlap


def parent_child_settings():
    parent_size = int(os.getenv("PARENT_CHUNK_SIZE", "1400"))
    child_size = int(os.getenv("CHILD_CHUNK_SIZE", "400"))
    child_overlap = int(os.getenv("CHILD_CHUNK_OVERLAP", "80"))
    if parent_size < 200 or child_size < 80 or child_overlap < 0 or child_overlap >= child_size:
        raise ValueError("Parent and child chunk sizes are invalid")
    if child_size >= parent_size:
        raise ValueError("CHILD_CHUNK_SIZE must be smaller than PARENT_CHUNK_SIZE")
    return parent_size, child_size, child_overlap


def contextual_header(filename: str | None, heading: str | None, page) -> str:
    parts = []
    if filename:
        parts.append(str(filename))
    if heading:
        parts.append(str(heading))
    if page is not None and page != "":
        parts.append(f"page {page}")
    return "[" + " | ".join(parts) + "]" if parts else ""


def _page_document(text: str, page_number: int) -> Document:
    return Document(
        page_content=text or "",
        metadata={
            "page": page_number,
            "page_number": page_number,
            "page_label": str(page_number),
        },
    )


def _table_markdown(table) -> str:
    rows = []
    for row in table or []:
        cells = [" ".join(str(cell or "").split()) for cell in row]
        if any(cells):
            rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return ""
    width = max(row.count("|") - 1 for row in rows)
    separator = "| " + " | ".join("---" for _ in range(max(width, 1))) + " |"
    return "\n".join([rows[0], separator, *rows[1:]])


def _extract_pages_pdfplumber(file_path: str) -> list[Document]:
    import pdfplumber

    pages = []
    with pdfplumber.open(file_path) as pdf:
        for index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables = []
            try:
                tables = page.extract_tables() or []
            except Exception:
                tables = []
            rendered = [_table_markdown(table) for table in tables]
            rendered = [block for block in rendered if block]
            if rendered:
                text = (text.rstrip() + "\n\n" + "\n\n".join(rendered)).strip()
            pages.append(_page_document(text, index))
    return pages


def _extract_pages_pypdf(file_path: str) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader

    pages = PyPDFLoader(file_path).load()
    normalized = []
    for index, page in enumerate(pages, start=1):
        metadata = dict(page.metadata or {})
        raw_page = metadata.get("page")
        if isinstance(raw_page, int) and raw_page >= 0 and "page_label" not in metadata:
            page_number = raw_page + 1
        else:
            try:
                page_number = int(metadata.get("page_label") or index)
            except (TypeError, ValueError):
                page_number = index
        normalized.append(_page_document(page.page_content or "", page_number))
    return normalized


def extract_pdf_pages(file_path: str) -> list[Document]:
    """Prefer table-aware extraction. Fall back to pypdf when pdfplumber is unavailable."""
    try:
        pages = _extract_pages_pdfplumber(file_path)
        if pages:
            return pages
    except Exception:
        pass
    return _extract_pages_pypdf(file_path)


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return [part for part in splitter.split_text(text or "") if part.strip()]


def _heading_for_page(text: str) -> str | None:
    from services.toc_index import _heading_from_text

    return _heading_from_text(text or "")


def _child_documents(pages, filename, parent_size, child_size, child_overlap):
    documents = []
    chunk_index = 0
    for page in pages:
        page_number = page.metadata.get("page_number") or page.metadata.get("page")
        heading = _heading_for_page(page.page_content)
        parents = _split_text(page.page_content, parent_size, 0) or [page.page_content]
        for parent_index, parent_text in enumerate(parents):
            parent_id = f"p{page_number}-{parent_index}"
            children = _split_text(parent_text, child_size, child_overlap) or [parent_text]
            for child_text in children:
                header = contextual_header(filename, heading, page_number)
                indexed = f"{header}\n{child_text}" if header else child_text
                documents.append(
                    Document(
                        page_content=indexed,
                        metadata={
                            "page": page_number,
                            "page_number": page_number,
                            "page_label": str(page_number),
                            "chunk_index": chunk_index,
                            "section_heading": heading,
                            "raw_text": child_text,
                            "parent_id": parent_id,
                            "parent_text": parent_text,
                            "contextual_header": header,
                        },
                    )
                )
                chunk_index += 1
    return documents


def _legacy_documents(pages, filename, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = splitter.split_documents(pages)
    for chunk_index, document in enumerate(documents):
        document.metadata = dict(document.metadata or {})
        document.metadata["chunk_index"] = chunk_index
        page_number = document.metadata.get("page_number") or document.metadata.get("page")
        heading = _heading_for_page(document.page_content)
        header = contextual_header(filename, heading, page_number)
        document.metadata["raw_text"] = document.page_content
        document.metadata["section_heading"] = heading
        document.metadata["contextual_header"] = header
        if header:
            document.page_content = f"{header}\n{document.page_content}"
    return documents


def process_pdf(file_bytes, chunk_size=None, chunk_overlap=None, filename=None):
    document_id = str(uuid.uuid4())
    explicit_legacy = chunk_size is not None or chunk_overlap is not None
    default_size, default_overlap = chunk_settings()
    chunk_size = default_size if chunk_size is None else chunk_size
    chunk_overlap = default_overlap if chunk_overlap is None else chunk_overlap

    with tempfile.NamedTemporaryFile(mode="wb", suffix=".pdf", delete=False) as temporary_file:
        file_path = temporary_file.name
        temporary_file.write(file_bytes)

    try:
        pages = extract_pdf_pages(file_path)
        if explicit_legacy:
            documents = _legacy_documents(pages, filename, chunk_size, chunk_overlap)
        else:
            parent_size, child_size, child_overlap = parent_child_settings()
            documents = _child_documents(pages, filename, parent_size, child_size, child_overlap)
        from services.toc_index import build_toc

        toc = build_toc(pages, documents)
    finally:
        os.remove(file_path)

    return {
        "document_id": document_id,
        "pages": pages,
        "chunks": documents,
        "toc": toc,
    }
