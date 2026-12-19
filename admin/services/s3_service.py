import json
import os
from pathlib import Path, PurePosixPath


AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_KMS_KEY_ID = os.getenv("S3_KMS_KEY_ID")

s3_client = None


def _bucket_name():
    return os.getenv("BUCKET_NAME")


def resolve_storage_backend() -> str:
    configured = os.getenv("STORAGE_BACKEND", "").strip().lower()
    if configured in {"local", "s3"}:
        return configured
    return "s3" if _bucket_name() else "local"


def _local_root() -> Path:
    return Path(os.getenv("LOCAL_STORAGE_DIR", "data/local_storage"))


def _get_s3_client():
    global s3_client
    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3", region_name=os.getenv("AWS_REGION", AWS_REGION))
    return s3_client


def _local_path(key: str) -> Path:
    path = _local_root() / key
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _encryption_args():
    kms_key = os.getenv("S3_KMS_KEY_ID", S3_KMS_KEY_ID)
    if kms_key:
        return {
            "ServerSideEncryption": "aws:kms",
            "SSEKMSKeyId": kms_key,
        }
    return {"ServerSideEncryption": "AES256"}


def _put_bytes(key: str, body: bytes, content_type: str) -> None:
    if resolve_storage_backend() == "local":
        _local_path(key).write_bytes(body)
        return
    bucket = _bucket_name()
    if not bucket:
        raise ValueError("BUCKET_NAME environment variable is not set")
    _get_s3_client().put_object(
        Bucket=bucket,
        Key=key,
        Body=body,
        ContentType=content_type,
        **_encryption_args(),
    )


def upload_pdf(file_bytes, document_id):
    _put_bytes(f"documents/{document_id}.pdf", file_bytes, "application/pdf")


def upload_original_document(file_bytes, document_id, filename, content_type):
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix not in {".pdf", ".csv"}:
        raise ValueError("Unsupported document type")
    _put_bytes(f"documents/{document_id}{suffix}", file_bytes, content_type)


def get_original_document(storage_key):
    if not isinstance(storage_key, str) or not storage_key.startswith("documents/"):
        raise ValueError("Invalid document storage key")
    return get_object(storage_key)


def upload_chunk(document_id, chunk_id, chunk_data):
    key = f"embeddings/{document_id}/{chunk_id}.json"
    _put_bytes(key, json.dumps(chunk_data).encode("utf-8"), "application/json")


def upload_toc(document_id, toc):
    key = f"toc/{document_id}.json"
    _put_bytes(key, json.dumps(toc).encode("utf-8"), "application/json")


def list_documents():
    documents = []
    if resolve_storage_backend() == "local":
        documents_dir = _local_root() / "documents"
        if not documents_dir.exists():
            return documents
        for path in sorted(documents_dir.iterdir()):
            if path.suffix.lower() not in {".pdf", ".csv"}:
                continue
            documents.append(
                {
                    "document_id": path.stem,
                    "filename": path.name,
                    "key": f"documents/{path.name}",
                }
            )
        return documents

    bucket = _bucket_name()
    response = _get_s3_client().list_objects_v2(Bucket=bucket, Prefix="documents/")
    for obj in response.get("Contents", []):
        key = obj["Key"]
        if key.lower().endswith((".pdf", ".csv")):
            filename = key.split("/")[-1]
            document_id = filename.rsplit(".", 1)[0]
            documents.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "key": key,
                }
            )
    return documents


def list_embedding_objects(document_id):
    if resolve_storage_backend() == "local":
        prefix_dir = _local_root() / "embeddings" / document_id
        if not prefix_dir.exists():
            return []
        return [
            {"Key": f"embeddings/{document_id}/{path.name}"}
            for path in sorted(prefix_dir.glob("*.json"))
        ]

    objects = []
    continuation_token = None
    bucket = _bucket_name()
    while True:
        params = {
            "Bucket": bucket,
            "Prefix": f"embeddings/{document_id}/",
        }
        if continuation_token:
            params["ContinuationToken"] = continuation_token
        response = _get_s3_client().list_objects_v2(**params)
        objects.extend(response.get("Contents", []))
        if not response.get("IsTruncated", False):
            break
        continuation_token = response.get("NextContinuationToken")
    return objects


def delete_document_objects(document_id: str) -> None:
    """Remove the original file and embedding JSON for one document."""
    if resolve_storage_backend() == "local":
        root = _local_root()
        for suffix in (".pdf", ".csv"):
            path = root / "documents" / f"{document_id}{suffix}"
            if path.exists():
                path.unlink()
        embedding_dir = root / "embeddings" / document_id
        if embedding_dir.exists():
            for child in embedding_dir.glob("*"):
                if child.is_file():
                    child.unlink()
            embedding_dir.rmdir()
        toc_path = root / "toc" / f"{document_id}.json"
        if toc_path.exists():
            toc_path.unlink()
        return

    bucket = _bucket_name()
    if not bucket:
        return
    client = _get_s3_client()
    keys = []
    for prefix in (f"documents/{document_id}", f"embeddings/{document_id}/", f"toc/{document_id}"):
        response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        keys.extend(item["Key"] for item in response.get("Contents", []))
    if keys:
        client.delete_objects(
            Bucket=bucket,
            Delete={"Objects": [{"Key": key} for key in keys]},
        )


def get_object(key):
    if resolve_storage_backend() == "local":
        return _local_path(key).read_bytes()
    bucket = _bucket_name()
    response = _get_s3_client().get_object(Bucket=bucket, Key=key)
    return response["Body"].read()
