import os
import json
import boto3


AWS_REGION = os.getenv(
    "AWS_REGION",
    "us-east-1"
)

BUCKET_NAME = os.getenv(
    "BUCKET_NAME"
)

S3_KMS_KEY_ID = os.getenv("S3_KMS_KEY_ID")

if not BUCKET_NAME:
    raise ValueError(
        "BUCKET_NAME environment variable is not set"
    )


s3_client = boto3.client(
    "s3",
    region_name=AWS_REGION
)


# ============================================================
# UPLOAD PDF
# ============================================================

def upload_pdf(
    file_bytes,
    document_id
):

    key = (
        f"documents/"
        f"{document_id}.pdf"
    )

    s3_client.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=file_bytes,
        ContentType="application/pdf",
        **_encryption_args()
    )


# ============================================================
# UPLOAD EMBEDDING CHUNK
# ============================================================

def upload_chunk(
    document_id,
    chunk_id,
    chunk_data
):

    key = (
        f"embeddings/"
        f"{document_id}/"
        f"{chunk_id}.json"
    )

    s3_client.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=json.dumps(chunk_data),
        ContentType="application/json",
        **_encryption_args()
    )


def _encryption_args():
    if S3_KMS_KEY_ID:
        return {
            "ServerSideEncryption": "aws:kms",
            "SSEKMSKeyId": S3_KMS_KEY_ID
        }
    return {"ServerSideEncryption": "AES256"}


# ============================================================
# LIST DOCUMENTS
# ============================================================

def list_documents():

    response = s3_client.list_objects_v2(
        Bucket=BUCKET_NAME,
        Prefix="documents/"
    )

    documents = []

    for obj in response.get(
        "Contents",
        []
    ):

        key = obj["Key"]

        if key.endswith(".pdf"):

            filename = key.split(
                "/"
            )[-1]

            document_id = filename.replace(
                ".pdf",
                ""
            )

            documents.append({

                "document_id":
                    document_id,

                "filename":
                    filename,

                "key":
                    key
            })

    return documents


# ============================================================
# LIST EMBEDDING OBJECTS
# ============================================================

def list_embedding_objects(
    document_id
):

    objects = []

    continuation_token = None

    while True:

        params = {
            "Bucket": BUCKET_NAME,
            "Prefix":
                f"embeddings/{document_id}/"
        }

        if continuation_token:

            params[
                "ContinuationToken"
            ] = continuation_token

        response = (
            s3_client
            .list_objects_v2(**params)
        )

        objects.extend(
            response.get(
                "Contents",
                []
            )
        )

        if not response.get(
            "IsTruncated",
            False
        ):

            break

        continuation_token = (
            response.get(
                "NextContinuationToken"
            )
        )

    return objects


# ============================================================
# GET OBJECT
# ============================================================

def get_object(key):

    response = s3_client.get_object(
        Bucket=BUCKET_NAME,
        Key=key
    )

    return response[
        "Body"
    ].read()