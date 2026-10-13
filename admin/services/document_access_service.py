from services.mongodb_service import get_db


def _collection():
    return get_db()["documents"]


def register_document(document_id, filename, user):
    _collection().insert_one(
        {
            "document_id": document_id,
            "filename": filename,
            "owner_id": user.user_id,
            "organization_id": user.organization_id,
        }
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
        {"_id": 0, "document_id": 1, "filename": 1},
    ).sort("filename", 1)
    return [
        {
            "document_id": record["document_id"],
            "filename": record["filename"],
            "key": f"documents/{record['document_id']}.pdf",
        }
        for record in records
    ]
