import os

from pymongo import MongoClient
from pymongo.errors import PyMongoError


MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "prototype_cloude")

_client = None
_db = None


def _use_memory_backend() -> bool:
    backend = os.getenv("MONGO_BACKEND", "").strip().lower()
    uri = os.getenv("MONGO_URI") or ""
    if backend == "memory" or uri.startswith("mongomock://"):
        return True
    if uri:
        return False
    return os.getenv("APP_ENV", "development").lower() != "production"


def _ensure_indexes(db):
    db["users"].create_index("email", unique=True, name="users_email_unique")
    db["documents"].create_index(
        "document_id", unique=True, name="documents_id_unique"
    )
    db["documents"].create_index(
        [("owner_id", 1), ("organization_id", 1)],
        name="documents_owner_org",
    )
    db["conversations"].create_index(
        [("owner_id", 1), ("organization_id", 1), ("updated_at", -1)],
        name="conversations_owner_org_updated",
    )
    db["conversations"].create_index(
        "session_id",
        unique=True,
        sparse=True,
        name="conversations_session_id_unique",
    )


def reset_db_cache():
    """Used by tests to swap Mongo backends between cases."""
    global _client, _db
    _client = None
    _db = None


def get_db():
    global _client
    global _db

    if _db is not None:
        return _db

    if _use_memory_backend():
        import mongomock

        _client = mongomock.MongoClient()
        db = _client[MONGO_DB_NAME]
        _ensure_indexes(db)
        _db = db
        return _db

    mongo_uri = os.getenv("MONGO_URI")
    if not mongo_uri:
        raise RuntimeError("MONGO_URI environment variable is not configured")

    try:
        _client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        _client.admin.command("ping")
        db = _client[MONGO_DB_NAME]
        _ensure_indexes(db)
        _db = db
        return _db
    except PyMongoError as exc:
        raise RuntimeError("MongoDB connection failed") from exc


def get_conversations_collection():
    return get_db()["conversations"]


def get_users_collection():
    return get_db()["users"]


def check_mongodb():
    get_db()
    return True
