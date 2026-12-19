import csv
import io
import uuid

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf.errors import PdfReadError
from services.privacy_service import redact_sensitive_data
from services.pdf_service import chunk_settings, process_pdf
from services.embedding_service import generate_embeddings
from services.faiss_store import persist_document_index
from services.s3_service import upload_pdf, upload_chunk


class InvalidDocumentError(ValueError):
    pass


def process_document(
    file_bytes,
    filename
):
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    document_id = str(uuid.uuid4())
    record_count = None
    if extension == "pdf":
        try:
            result = process_pdf(file_bytes, filename=filename)
        except PdfReadError as exc:
            raise InvalidDocumentError("The PDF could not be parsed.") from exc
        document_id = result["document_id"]
        documents = result["chunks"]
        page_count = len(result["pages"])
        toc_pages = result["pages"]
    elif extension == "csv":
        documents, record_count = _process_csv(file_bytes)
        page_count = 0
    else:
        raise InvalidDocumentError("Only PDF and CSV documents are supported")

    for document in documents:
        document.page_content = redact_sensitive_data(document.page_content)
        metadata = dict(document.metadata or {})
        for key in ("raw_text", "parent_text", "contextual_header", "section_heading"):
            if metadata.get(key):
                metadata[key] = redact_sensitive_data(str(metadata[key]))
        document.metadata = metadata

    toc = []
    if extension == "pdf":
        from services.toc_index import build_toc

        # Rebuild after redaction so the stored section summary cannot keep a raw secret.
        toc = build_toc(toc_pages, documents)

    # -------------------------
    # Generate embeddings
    # -------------------------

    embeddings = generate_embeddings(
        documents
    )

    # -------------------------
    # Upload original PDF
    # -------------------------

    if extension == "pdf":
        upload_pdf(file_bytes, document_id)
    else:
        from services.s3_service import upload_original_document

        upload_original_document(
            file_bytes,
            document_id,
            filename,
            "text/csv",
        )

    # -------------------------
    # Upload chunks
    # -------------------------

    stored_chunks = []
    for index, (document, embedding) in enumerate(
        zip(documents, embeddings)
    ):

        chunk_id = str(uuid.uuid4())

        chunk_data = {

            "chunk_id": chunk_id,

            "document_id": document_id,

            "chunk_index": index,

            "filename": filename,

            "text": document.page_content,

            "embedding": embedding,

            "metadata": document.metadata
        }

        upload_chunk(
            document_id,
            chunk_id,
            chunk_data
        )
        stored_chunks.append(chunk_data)

    try:
        persist_document_index(document_id, stored_chunks)
    except Exception:
        # Retrieval can rebuild the FAISS index from stored chunk records.
        pass

    if toc:
        try:
            from services.toc_index import save_toc

            save_toc(document_id, toc)
        except Exception:
            # Retrieval still works for documents that have no TOC file.
            pass

    return {

        "document_id": document_id,

        "filename": filename,

        "file_type": extension,

        "pages": page_count,

        "chunks": len(documents),

        "records": record_count if extension == "csv" else None
    }


def _process_csv(file_bytes):
    try:
        text = file_bytes.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        if not reader.fieldnames or not any(
            (header or "").strip() for header in reader.fieldnames
        ):
            raise InvalidDocumentError("The CSV must contain a header row.")

        headers = [header.strip() if header else "" for header in reader.fieldnames]
        if any(not header for header in headers):
            raise InvalidDocumentError("The CSV contains an empty column name.")
        if len({header.casefold() for header in headers}) != len(headers):
            raise InvalidDocumentError("The CSV contains duplicate column names.")

        rows = []
        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise InvalidDocumentError(
                    f"The CSV row {row_number} does not match the header columns."
                )
            values = [
                f"{header}: {(row.get(original) or '').strip()}"
                for header, original in zip(headers, reader.fieldnames)
            ]
            if not any(value.split(": ", 1)[1] for value in values):
                continue
            rows.append(f"Row {row_number}: " + "; ".join(values))
        if not rows:
            raise InvalidDocumentError("The CSV contains no data records.")
        chunk_size, chunk_overlap = chunk_settings()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        chunks = splitter.split_text("\n".join(rows))
        documents = [
            Document(page_content=chunk, metadata={"chunk_index": index})
            for index, chunk in enumerate(chunks)
        ]
        return documents, len(rows)
    except UnicodeDecodeError as exc:
        raise InvalidDocumentError("The CSV must be UTF-8 encoded.") from exc
    except csv.Error as exc:
        raise InvalidDocumentError("The CSV format is invalid.") from exc