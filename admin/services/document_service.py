import uuid

from services.privacy_service import redact_sensitive_data
from services.pdf_service import process_pdf
from services.embedding_service import generate_embeddings
from services.s3_service import upload_pdf, upload_chunk


def process_document(
    file_bytes,
    filename
):

    # -------------------------
    # PDF processing
    # -------------------------

    result = process_pdf(file_bytes)

    document_id = result["document_id"]
    documents = result["chunks"]
    pages = result["pages"]

    for document in documents:
        document.page_content = redact_sensitive_data(document.page_content)

    # -------------------------
    # Generate embeddings
    # -------------------------

    embeddings = generate_embeddings(
        documents
    )

    # -------------------------
    # Upload original PDF
    # -------------------------

    upload_pdf(
        file_bytes,
        document_id
    )

    # -------------------------
    # Upload chunks
    # -------------------------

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

    return {

        "document_id": document_id,

        "filename": filename,

        "pages": len(pages),

        "chunks": len(documents)
    }