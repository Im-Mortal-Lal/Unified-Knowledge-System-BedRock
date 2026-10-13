import os
import tempfile
import uuid

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdf(file_bytes):

    document_id = str(uuid.uuid4())

    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=".pdf",
        delete=False,
    ) as temporary_file:
        file_path = temporary_file.name
        temporary_file.write(file_bytes)

    try:
        pages = PyPDFLoader(file_path).load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        documents = splitter.split_documents(pages)
    finally:
        os.remove(file_path)

    return {
        "document_id": document_id,
        "pages": pages,
        "chunks": documents
    }