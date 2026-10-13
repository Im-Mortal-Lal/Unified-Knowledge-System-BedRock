import os
import requests


BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://host.docker.internal:8003"
)

def get_documents():

    response = requests.get(
        f"{BACKEND_URL}/documents",
        timeout=30
    )

    response.raise_for_status()

    return response.json()["documents"]


def upload_document(uploaded_file):

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf"
        )
    }

    response = requests.post(
        f"{BACKEND_URL}/documents",
        files=files,
        timeout=120
    )

    response.raise_for_status()

    return response.json()


def chat_with_documents(
    question,
    document_ids
):

    response = requests.post(
        f"{BACKEND_URL}/chat",
        json={
            "question": question,
            "document_ids": document_ids
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()