from services.mongodb_service import get_db


def _collection():
    return get_db()["documents"]


def register_document(document_id, filename, user):
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in {"pdf", "csv"}:
        raise ValueError("Unsupported document type")
    _collection().insert_one(
        {
            "document_id": document_id,
            "filename": filename,
            "file_type": extension,
            "storage_key": f"documents/{document_id}.{extension}",
            "owner_id": user.user_id,
            "organization_id": user.organization_id,
        }
    )


def get_accessible_documents(document_ids, user):
    if get_accessible_document_ids(document_ids, user) is None:
        return None
    return list(
        _collection().find(
            {
                "document_id": {"$in": list(dict.fromkeys(document_ids))},
                "owner_id": user.user_id,
                "organization_id": user.organization_id,
            },
            {
                "_id": 0,
                "document_id": 1,
                "filename": 1,
                "file_type": 1,
                "storage_key": 1,
            },
        )
    )


def get_accessible_document_ids(document_ids, user):
    if (
        not isinstance(document_ids, list)
        or not document_ids
        or len(document_ids) > 100
        or any(not isinstance(item, str) or not item for item in document_ids)
    ):
        return None

    unique_ids = list(dict.fromkeys(document_ids))
    records = _collection().find(
        {
            "document_id": {"$in": unique_ids},
            "owner_id": user.user_id,
            "organization_id": user.organization_id,
        },
        {"document_id": 1},
    )
    authorized = {record["document_id"] for record in records}
    if authorized != set(unique_ids):
        return None
    return unique_ids


def list_accessible_documents(user):
    records = _collection().find(
        {
            "owner_id": user.user_id,
            "organization_id": user.organization_id,
        },
        {
            "_id": 0,
            "document_id": 1,
            "filename": 1,
            "file_type": 1,
            "storage_key": 1,
        },
    ).sort("filename", 1)
    return [
        {
            "document_id": record["document_id"],
            "filename": record["filename"],
            "file_type": record.get(
                "file_type",
                record.get("filename", "").rsplit(".", 1)[-1].lower(),
            ),
            "key": record.get(
                "storage_key",
                f"documents/{record['document_id']}."
                f"{record.get('filename', '').rsplit('.', 1)[-1].lower()}",
            ),
        }
        for record in records
    ]
