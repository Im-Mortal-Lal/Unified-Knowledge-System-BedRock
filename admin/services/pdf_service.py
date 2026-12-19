import os
import tempfile
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_settings():
    chunk_size = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "200"))
    if chunk_size < 50 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_SIZE must be >= 50 and CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    return chunk_size, chunk_overlap


def _normalize_page_metadata(pages):
    for index, page in enumerate(pages, start=1):
        metadata = dict(page.metadata or {})
        raw_page = metadata.get("page")
        # PyPDFLoader stores a 0-based page index; citations expose 1-based pages.
        if isinstance(raw_page, int) and raw_page >= 0 and "page_label" not in metadata:
            page_number = raw_page + 1
        else:
            try:
                page_number = int(metadata.get("page_label") or index)
            except (TypeError, ValueError):
                page_number = index
        metadata["page"] = page_number
        metadata["page_number"] = page_number
        metadata["page_label"] = str(page_number)
        page.metadata = metadata
    return pages


def process_pdf(file_bytes, chunk_size=None, chunk_overlap=None):
    document_id = str(uuid.uuid4())
    default_size, default_overlap = chunk_settings()
    chunk_size = default_size if chunk_size is None else chunk_size
    chunk_overlap = default_overlap if chunk_overlap is None else chunk_overlap

    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=".pdf",
        delete=False,
    ) as temporary_file:
        file_path = temporary_file.name
        temporary_file.write(file_bytes)

    try:
        pages = _normalize_page_metadata(PyPDFLoader(file_path).load())
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        documents = splitter.split_documents(pages)
        for chunk_index, document in enumerate(documents):
            document.metadata = dict(document.metadata or {})
            document.metadata["chunk_index"] = chunk_index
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
