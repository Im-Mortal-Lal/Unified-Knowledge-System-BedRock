from datetime import datetime, timezone
import os
import uuid

from bson import ObjectId
from bson.errors import InvalidId

from services.mongodb_service import (
    get_conversations_collection
)


def _now():

    return datetime.now(timezone.utc)


# ============================================================
# CREATE CONVERSATION
# ============================================================

def create_conversation(title, user):

    collection = get_conversations_collection()
    object_id = ObjectId()

    conversation = {

        "_id": object_id,

        "session_id": str(object_id),

        "title": title,

        "owner_id": user.user_id,

        "organization_id": user.organization_id,

        "created_at": _now(),

        "updated_at": _now(),

        "messages": []

    }

    result = collection.insert_one(
        conversation
    )

    conversation["_id"] = result.inserted_id

    return conversation


# ============================================================
# GET ALL CONVERSATIONS
# ============================================================

def get_all_conversations(user, limit=None, offset=0):

    collection = get_conversations_collection()

    conversations = collection.find(
        {
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        },
        {
            "title": 1,
            "session_id": 1,
            "created_at": 1,
            "updated_at": 1
        }
    ).sort(
        "updated_at",
        -1
    )
    if offset:
        conversations = conversations.skip(offset)
    if limit is not None:
        conversations = conversations.limit(limit)

    result = []

    for conversation in conversations:

        result.append({

            "conversation_id":
                str(conversation["_id"]),

            "session_id":
                conversation.get("session_id", str(conversation["_id"])),

            "title":
                conversation.get(
                    "title",
                    "New Chat"
                ),

            "created_at":
                conversation.get(
                    "created_at"
                ),

            "updated_at":
                conversation.get(
                    "updated_at"
                )

        })

    return result


# ============================================================
# GET SINGLE CONVERSATION
# ============================================================

def get_conversation(conversation_id, user):

    collection = get_conversations_collection()

    object_id = _parse_conversation_id(conversation_id)
    if object_id is None:
        return None

    conversation = collection.find_one(
        {
            "$or": [
                {"session_id": conversation_id},
                {"_id": object_id},
            ],
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        }
    )

    if not conversation:

        return None

    return {

        "conversation_id":
            str(conversation["_id"]),

        "session_id":
            conversation.get("session_id", str(conversation["_id"])),

        "title":
            conversation.get(
                "title",
                "New Chat"
            ),

        "created_at":
            conversation.get(
                "created_at"
            ),

        "updated_at":
            conversation.get(
                "updated_at"
            ),

        "messages": conversation.get("messages", [])

    }


MAX_STORED_MESSAGES = 100
MAX_CONTEXT_MESSAGES = int(os.getenv("CHAT_HISTORY_MAX_MESSAGES", "12"))
MAX_CONTEXT_CHARS = int(os.getenv("CHAT_HISTORY_MAX_CHARS", "12000"))
if MAX_CONTEXT_MESSAGES < 1 or MAX_CONTEXT_CHARS < 1:
    raise RuntimeError("Chat history context limits must be positive integers")


def _parse_conversation_id(conversation_id):
    try:
        return ObjectId(conversation_id)
    except (InvalidId, TypeError, ValueError):
        return None


def get_conversation_context(conversation_id, user):
    conversation = get_conversation(conversation_id, user)
    if conversation is None:
        return None

    recent = []
    remaining_chars = MAX_CONTEXT_CHARS
    for message in reversed(conversation["messages"]):
        if message.get("status") == "failed":
            continue
        role = message.get("role")
        content = message.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        if len(recent) >= MAX_CONTEXT_MESSAGES or remaining_chars <= 0:
            break
        selected_content = content[-remaining_chars:]
        recent.append({"role": role, "content": selected_content})
        remaining_chars -= len(selected_content)

    return list(reversed(recent))


# ============================================================
# ADD MESSAGE
# ============================================================

def add_message(
    conversation_id,
    role,
    content,
    user,
    sources=None,
    graph_trace=None,
):

    collection = get_conversations_collection()

    object_id = _parse_conversation_id(conversation_id)
    if object_id is None:
        raise ValueError(
            "Invalid conversation ID"
        )

    message = {

        "message_id": str(uuid.uuid4()),

        "role": role,

        "content": content,

        "timestamp": _now()

    }

    if sources is not None:

        message["sources"] = sources

    if graph_trace is not None:

        message["graph_trace"] = graph_trace

    result = collection.update_one(

        {
            "$or": [
                {"session_id": conversation_id},
                {"_id": object_id},
            ],
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        },

        {
            "$push": {
                "messages": {
                    "$each": [message],
                    "$slice": -MAX_STORED_MESSAGES,
                }
            },

            "$set": {
                "session_id": conversation_id,
                "updated_at": _now()
            }

        }

    )

    if result.matched_count == 0:
        raise ValueError(
            "Conversation not found"
        )


def add_exchange(conversation_id, question, answer, user, sources=None, graph_trace=None):
    now = _now()
    user_message = {
        "message_id": str(uuid.uuid4()),
        "role": "user",
        "content": question,
        "timestamp": now,
    }
    assistant_message = {
        "message_id": str(uuid.uuid4()),
        "role": "assistant",
        "content": answer,
        "timestamp": now,
    }
    if sources is not None:
        assistant_message["sources"] = sources
    if graph_trace is not None:
        assistant_message["graph_trace"] = graph_trace

    collection = get_conversations_collection()
    object_id = _parse_conversation_id(conversation_id)
    if object_id is None:
        raise ValueError("Invalid conversation ID")

    query = {
        "$or": [
            {"session_id": conversation_id},
            {"_id": object_id},
        ],
        "owner_id": user.user_id,
        "organization_id": user.organization_id,
    }
    result = collection.update_one(
        query,
        {
            "$push": {
                "messages": {
                    "$each": [user_message, assistant_message],
                    "$slice": -MAX_STORED_MESSAGES,
                }
            },
            "$set": {
                "session_id": conversation_id,
                "updated_at": now,
            },
        },
    )
    if result.matched_count == 0:
        raise ValueError("Conversation not found")

    collection.update_one(
        {
            **query,
            "title": {"$in": ["New Chat", "New chat", ""]},
        },
        {
            "$set": {
                "session_id": conversation_id,
                "title": question if len(question) <= 80 else question[:77].rstrip() + "...",
                "updated_at": now,
            }
        },
    )


# ============================================================
# UPDATE TITLE
# ============================================================

def update_conversation_title(
    conversation_id,
    title,
    user
):

    collection = get_conversations_collection()

    object_id = _parse_conversation_id(conversation_id)
    if object_id is None:
        raise ValueError(
            "Invalid conversation ID"
        )

    result = collection.update_one(

        {
            "$or": [
                {"session_id": conversation_id},
                {"_id": object_id},
            ],
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        },

        {
            "$set": {

                "session_id": conversation_id,

                "title": title,

                "updated_at": _now()

            }
        }

    )

    if result.matched_count == 0:
        raise ValueError("Conversation not found")


# ============================================================
# DELETE CONVERSATION
# ============================================================

def delete_conversation(
    conversation_id,
    user
):

    collection = get_conversations_collection()

    object_id = _parse_conversation_id(conversation_id)
    if object_id is None:
        return False

    result = collection.delete_one(
        {
            "$or": [
                {"session_id": conversation_id},
                {"_id": object_id},
            ],
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        }
    )

    return result.deleted_count > 0