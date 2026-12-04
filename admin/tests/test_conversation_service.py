import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bson import ObjectId

from services.auth_service import UserContext
from services.conversation_service import (
    add_exchange,
    create_conversation,
    get_conversation_context,
)


CONVERSATION_ID = "650000000000000000000001"


class ConversationServiceTests(unittest.TestCase):
    def setUp(self):
        self.user = UserContext(user_id="user-1", organization_id="org-1")

    def test_create_persists_a_stable_session_id_for_the_owner(self):
        class Collection:
            inserted = None

            def insert_one(self, conversation):
                self.inserted = conversation
                return SimpleNamespace(inserted_id=conversation["_id"])

        collection = Collection()
        with patch(
            "services.conversation_service.get_conversations_collection",
            return_value=collection,
        ):
            conversation = create_conversation("New Chat", self.user)

        self.assertEqual(conversation["session_id"], str(conversation["_id"]))
        self.assertEqual(collection.inserted["owner_id"], "user-1")
        self.assertEqual(collection.inserted["organization_id"], "org-1")
        self.assertEqual(collection.inserted["messages"], [])

    def test_add_exchange_atomically_appends_ordered_messages_and_bounds_history(self):
        class Collection:
            query = None
            updates = None

            def __init__(self):
                self.updates = []

            def update_one(self, query, update):
                self.query = query
                self.updates.append(update)
                return SimpleNamespace(matched_count=1)

        collection = Collection()
        with patch(
            "services.conversation_service.get_conversations_collection",
            return_value=collection,
        ):
            add_exchange(
                CONVERSATION_ID,
                "What are the exceptions?",
                "The policy lists two exceptions.",
                self.user,
                sources=[{"document_id": "doc-1", "chunk_id": "chunk-1"}],
            )

        self.assertEqual(collection.query["owner_id"], "user-1")
        self.assertEqual(collection.query["organization_id"], "org-1")
        exchange_update = collection.updates[0]
        messages = exchange_update["$push"]["messages"]["$each"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(messages[0]["content"], "What are the exceptions?")
        self.assertEqual(messages[1]["sources"][0]["chunk_id"], "chunk-1")
        self.assertEqual(exchange_update["$push"]["messages"]["$slice"], -100)
        self.assertTrue(all(message["message_id"] for message in messages))

    def test_context_is_session_scoped_recent_and_character_bounded(self):
        class Collection:
            def find_one(self, query):
                self.query = query
                return {
                    "_id": ObjectId(CONVERSATION_ID),
                    "session_id": CONVERSATION_ID,
                    "owner_id": "user-1",
                    "organization_id": "org-1",
                    "messages": [
                        {"role": "user", "content": "older message"},
                        {"role": "assistant", "content": "a" * 12},
                        {"role": "user", "content": "b" * 12},
                        {"role": "user", "content": "failed", "status": "failed"},
                    ],
                }

        collection = Collection()
        with patch(
            "services.conversation_service.get_conversations_collection",
            return_value=collection,
        ), patch(
            "services.conversation_service.MAX_CONTEXT_MESSAGES",
            3,
        ), patch(
            "services.conversation_service.MAX_CONTEXT_CHARS",
            16,
        ):
            context = get_conversation_context(CONVERSATION_ID, self.user)

        self.assertEqual(
            context,
            [
                {"role": "assistant", "content": "a" * 4},
                {"role": "user", "content": "b" * 12},
            ],
        )
        self.assertEqual(collection.query["owner_id"], "user-1")
        self.assertEqual(collection.query["organization_id"], "org-1")

    def test_invalid_session_id_has_no_context(self):
        self.assertIsNone(get_conversation_context("malformed-session", self.user))


if __name__ == "__main__":
    unittest.main()
