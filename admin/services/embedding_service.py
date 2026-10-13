import os

from langchain_aws import BedrockEmbeddings


AWS_REGION = os.getenv(
    "AWS_REGION",
    "us-east-1"
)


embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v1",
    region_name=AWS_REGION
)


def generate_embeddings(documents):

    texts = [
        document.page_content
        for document in documents
    ]

    return embeddings.embed_documents(texts)