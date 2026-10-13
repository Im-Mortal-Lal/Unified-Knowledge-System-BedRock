import os
import json
import uuid
import tempfile
import logging

import boto3
import streamlit as st

from langchain_aws import BedrockEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from services.privacy_service import redact_sensitive_data


# ============================================================
# AWS CONFIGURATION
# ============================================================

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
BUCKET_NAME = os.getenv("BUCKET_NAME")
S3_KMS_KEY_ID = os.getenv("S3_KMS_KEY_ID")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
logger = logging.getLogger(__name__)


if not BUCKET_NAME:
    raise ValueError("BUCKET_NAME environment variable is not set")


# ============================================================
# AWS CLIENTS
# ============================================================

s3_client = boto3.client(
    "s3",
    region_name=AWS_REGION
)


embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v1",
    region_name=AWS_REGION
)


# ============================================================
# UTILITY
# ============================================================

def get_unique_id():
    return str(uuid.uuid4())


# ============================================================
# PDF PROCESSING
# ============================================================

def _encryption_args():
    if S3_KMS_KEY_ID:
        return {
            "ServerSideEncryption": "aws:kms",
            "SSEKMSKeyId": S3_KMS_KEY_ID
        }
    return {"ServerSideEncryption": "AES256"}


def process_pdf(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    if (
        len(file_bytes) > MAX_UPLOAD_BYTES
        or not file_bytes.startswith(b"%PDF-")
    ):
        raise ValueError("The upload is not a valid PDF or exceeds the size limit.")

    document_id = get_unique_id()

    with tempfile.NamedTemporaryFile(
        mode="wb",
        suffix=".pdf",
        delete=False,
    ) as temporary_file:
        saved_file_path = temporary_file.name
        temporary_file.write(file_bytes)

    try:
        pages = PyPDFLoader(saved_file_path).load()
    finally:
        if os.path.exists(saved_file_path):
            os.remove(saved_file_path)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    documents = text_splitter.split_documents(pages)
    for document in documents:
        document.page_content = redact_sensitive_data(document.page_content)

    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    texts = [
        document.page_content
        for document in documents
    ]

    doc_embeddings = embeddings.embed_documents(texts)

    # --------------------------------------------------------
    # Upload original PDF to S3
    # --------------------------------------------------------

    s3_client.put_object(
        Bucket=BUCKET_NAME,
        Key=f"documents/{document_id}.pdf",
        Body=file_bytes,
        ContentType="application/pdf",
        **_encryption_args()
    )

    # --------------------------------------------------------
    # Upload chunks + embeddings to S3
    # --------------------------------------------------------

    progress = st.progress(0)

    for index, (document, embedding) in enumerate(
        zip(documents, doc_embeddings)
    ):

        chunk_id = get_unique_id()

        chunk_data = {
            "chunk_id": chunk_id,
            "document_id": document_id,
            "chunk_index": index,
            "text": document.page_content,
            "embedding": embedding,
            "metadata": document.metadata
        }

        s3_client.put_object(
            Bucket=BUCKET_NAME,
            Key=f"embeddings/{document_id}/{chunk_id}.json",
            Body=json.dumps(chunk_data),
            ContentType="application/json",
            **_encryption_args()
        )

        progress.progress(
            (index + 1) / len(documents)
        )

    return document_id, len(pages), len(documents)


# ============================================================
# STREAMLIT APPLICATION
# ============================================================

def main():

    st.title("Admin Panel")

    if os.getenv("ADMIN_UPLOAD_ENABLED", "false").lower() != "true":
        st.error(
            "The standalone uploader is disabled. Use the authenticated "
            "FastAPI upload endpoint instead."
        )
        return

    st.write(
        "Upload a PDF to process and generate embeddings."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if uploaded_file is None:
        return

    if st.button("Process PDF"):

        try:

            with st.spinner(
                "Processing PDF..."
            ):

                document_id, page_count, chunk_count = process_pdf(
                    uploaded_file
                )

            st.success(
                "PDF processed successfully!"
            )

            st.write(
                f"Document ID: {document_id}"
            )

            st.write(
                f"Pages: {page_count}"
            )

            st.write(
                f"Chunks: {chunk_count}"
            )

        except Exception as exc:
            logger.error("Standalone document processing failed (%s)", type(exc).__name__)
            st.error("The document could not be processed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()