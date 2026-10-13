from datetime import datetime, timezone

from bson import ObjectId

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

    conversation = {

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

def get_all_conversations(user):

    collection = get_conversations_collection()

    conversations = collection.find(
        {
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        },
        {
            "title": 1,
            "created_at": 1,
            "updated_at": 1
        }
    ).sort(
        "updated_at",
        -1
    )

    result = []

    for conversation in conversations:

        result.append({

            "conversation_id":
                str(conversation["_id"]),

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

    try:

        object_id = ObjectId(
            conversation_id
        )

    except Exception:

        return None

    conversation = collection.find_one(
        {
            "_id": object_id,
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        }
    )

    if not conversation:

        return None

    return {

        "conversation_id":
            str(conversation["_id"]),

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

        "messages":
            conversation.get(
                "messages",
                []
            )

    }


# ============================================================
# ADD MESSAGE
# ============================================================

def add_message(
    conversation_id,
    role,
    content,
    user,
    sources=None
):

    collection = get_conversations_collection()

    try:

        object_id = ObjectId(
            conversation_id
        )

    except Exception:

        raise ValueError(
            "Invalid conversation ID"
        )

    message = {

        "role": role,

        "content": content,

        "timestamp": _now()

    }

    if sources is not None:

        message["sources"] = sources

    result = collection.update_one(

        {
            "_id": object_id,
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        },

        {
            "$push": {
                "messages": message
            },

            "$set": {
                "updated_at": _now()
            }

        }

    )

    if result.matched_count == 0:

        raise ValueError(
            "Conversation not found"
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

    try:

        object_id = ObjectId(
            conversation_id
        )

    except Exception:

        raise ValueError(
            "Invalid conversation ID"
        )

    result = collection.update_one(

        {
            "_id": object_id,
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        },

        {
            "$set": {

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

    try:

        object_id = ObjectId(
            conversation_id
        )

    except Exception:

        return False

    result = collection.delete_one(
        {
            "_id": object_id,
            "owner_id": user.user_id,
            "organization_id": user.organization_id
        }
    )

    return result.deleted_count > 0