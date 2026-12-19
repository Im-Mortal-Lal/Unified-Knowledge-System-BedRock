import base64
import hashlib
import hmac
import json
import logging
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("BUCKET_NAME", "synthetic-test-bucket")
os.environ.setdefault("STORAGE_BACKEND", "s3")
os.environ.setdefault("GRADE_BACKEND", "lexical")

from bson import ObjectId
from fastapi.testclient import TestClient

import app as api
from services import chat_service, retrieval_service
from services.auth_service import UserContext, create_csrf_token
from services.conversation_service import delete_conversation, get_conversation
from services.document_access_service import get_accessible_document_ids
from services.document_service import process_document
from services.privacy_service import detect_sensitive_data, redact_sensitive_data


TEST_SECRET = "synthetic-test-signing-secret-with-more-than-32-bytes"
CONVERSATION_ID = "650000000000000000000001"


def _encode(value):
    return base64.urlsafe_b64encode(
        json.dumps(value, separators=(",", ":")).encode()
    ).rstrip(b"=").decode()


def _token(user_id="user-1", organization_id="org-1", expires_in=300):
    header = _encode({"alg": "HS256", "typ": "JWT"})
    claims = _encode(
        {
            "sub": user_id,
            "org_id": organization_id,
            "exp": time.time() + expires_in,
            "iss": "https://identity.example.invalid/",
            "aud": "document-ai-api",
        }
    )
    signing_input = f"{header}.{claims}".encode("ascii")
    signature = hmac.new(TEST_SECRET.encode(), signing_input, hashlib.sha256).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).rstrip(b"=").decode()
    return f"{header}.{claims}.{encoded_signature}"


class PrivacyDetectionTests(unittest.TestCase):
    def test_detects_and_masks_common_sensitive_values(self):
        message = (
            "Contact test.person@example.invalid or +1 (555) 212-3456; "
            "api_key=synthetic-test-api-key-value; "
            "password='synthetic pass phrase'; "
            "SSN 123-45-6789"
        )

        labels = detect_sensitive_data(message)
        redacted = redact_sensitive_data(message)

        self.assertIn("email", labels)
        self.assertIn("phone", labels)
        self.assertIn("credential", labels)
        self.assertIn("ssn", labels)
        for value in (
            "test.person@example.invalid",
            "+1 (555) 212-3456",
            "synthetic-test-api-key-value",
            "synthetic pass phrase",
            "123-45-6789",
        ):
            self.assertNotIn(value, redacted)

    def test_masks_api_key_like_strings(self):
        value = "AKIA1234567890ABCDEF"
        self.assertIn("api_key", detect_sensitive_data(value))
        self.assertNotIn(value, redact_sensitive_data(value))

    def test_masks_city_and_address_fields_without_masking_ordinary_mentions(self):
        message = (
            'City: New York; address: "123 Main St, Seattle, WA"; '
            "city_name=Boston"
        )

        self.assertIn("city", detect_sensitive_data(message))
        self.assertIn("address", detect_sensitive_data(message))
        redacted = redact_sensitive_data(message)
        self.assertIn("City: [REDACTED_CITY]", redacted)
        self.assertIn('address: "[REDACTED_ADDRESS]"', redacted)
        self.assertIn("city_name=[REDACTED_CITY]", redacted)
        self.assertNotIn("New York", redacted)
        self.assertNotIn("Seattle", redacted)
        self.assertNotIn("Boston", redacted)
        self.assertEqual(
            redact_sensitive_data("I moved from Boston to Seattle."),
            "I moved from Boston to Seattle.",
        )
        self.assertEqual(
            redact_sensitive_data(
                '{"city": "Boston", "address": "123 Main St, Seattle"}'
            ),
            '{"city": "[REDACTED_CITY]", "address": "[REDACTED_ADDRESS]"}',
        )

    def test_ordinary_questions_are_not_blocked_or_changed(self):
        question = "How does password reset work in the onboarding process?"
        self.assertEqual(redact_sensitive_data(question), question)
        self.assertEqual(detect_sensitive_data(question), [])

    def test_custom_detection_patterns_are_operator_configurable(self):
        with patch.dict(os.environ, {"PRIVACY_CUSTOM_PATTERNS": '["EMP-[0-9]{5}"]'}):
            self.assertEqual(
                redact_sensitive_data("Employee EMP-12345"),
                "Employee [REDACTED_CUSTOM]",
            )


class PrivacyApiTestSetup(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app, raise_server_exceptions=False)
        self.environment = patch.dict(
            os.environ,
            {
                "AUTH_JWT_SECRET": TEST_SECRET,
                "AUTH_JWT_ISSUER": "https://identity.example.invalid/",
                "AUTH_JWT_AUDIENCE": "document-ai-api",
            },
        )
        self.environment.start()
        self.headers = {"Authorization": f"Bearer {_token()}"}

    def tearDown(self):
        self.environment.stop()
        self.client.close()


class AuthenticationCookieTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app, raise_server_exceptions=False)
        self.environment = patch.dict(
            os.environ,
            {
                "AUTH_JWT_SECRET": TEST_SECRET,
                "AUTH_JWT_ISSUER": "https://identity.example.invalid/",
                "AUTH_JWT_AUDIENCE": "document-ai-api",
                "AUTH_COOKIE_SECURE": "false",
            },
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.client.close()

    def test_login_sets_http_only_session_cookie_and_does_not_return_jwt(self):
        user = {
            "user_id": "synthetic-user",
            "organization_id": "synthetic-org",
            "email": "synthetic@example.invalid",
        }
        with patch("app.authenticate_user", return_value=user):
            response = self.client.post(
                "/auth/login",
                json={"email": user["email"], "password": "synthetic-password"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertNotIn("access_token", response.json())
        self.assertTrue(response.json()["csrf_token"])
        self.assertEqual(response.cookies.get("session") is not None, True)
        session_cookie = next(
            value for value in response.headers.get_list("set-cookie")
            if value.startswith("session=")
        )
        csrf_cookie = next(
            value for value in response.headers.get_list("set-cookie")
            if value.startswith("csrf_token=")
        )
        self.assertIn("HttpOnly", session_cookie)
        self.assertIn("SameSite=lax", session_cookie)
        self.assertNotIn("HttpOnly", csrf_cookie)

    def test_production_login_sets_secure_host_prefixed_cookies(self):
        user = {
            "user_id": "synthetic-user",
            "organization_id": "synthetic-org",
            "email": "synthetic@example.invalid",
        }
        with patch.dict(
            os.environ,
            {"APP_ENV": "production", "AUTH_COOKIE_SECURE": "true"},
        ), patch("app.authenticate_user", return_value=user):
            response = self.client.post(
                "/auth/login",
                json={"email": user["email"], "password": "synthetic-password"},
            )

        self.assertEqual(response.status_code, 200)
        cookies = response.headers.get_list("set-cookie")
        session_cookie = next(value for value in cookies if value.startswith("__Host-session="))
        csrf_cookie = next(value for value in cookies if value.startswith("__Host-csrf="))
        self.assertIn("Secure", session_cookie)
        self.assertIn("HttpOnly", session_cookie)
        self.assertIn("Path=/", session_cookie)
        self.assertIn("Secure", csrf_cookie)
        self.assertNotIn("HttpOnly", csrf_cookie)

    def test_cookie_mutations_require_csrf_header(self):
        self.client.cookies.set("session", _token())
        self.client.cookies.set("csrf_token", create_csrf_token(_token()))
        response = self.client.post("/conversations")
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["detail"], "A valid CSRF token is required.")

    def test_valid_csrf_cookie_allows_authenticated_mutation(self):
        token = _token()
        csrf_token = create_csrf_token(token)
        self.client.cookies.set("session", token)
        self.client.cookies.set("csrf_token", csrf_token)
        with patch(
            "app.create_conversation",
            return_value={
                "_id": ObjectId(CONVERSATION_ID),
                "session_id": CONVERSATION_ID,
                "title": "New Chat",
            },
        ):
            response = self.client.post(
                "/conversations",
                headers={"X-CSRF-Token": csrf_token},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["conversation_id"], CONVERSATION_ID)
        self.assertEqual(response.json()["session_id"], CONVERSATION_ID)

    def test_expired_and_invalid_jwts_are_rejected(self):
        for token in (_token(expires_in=-1), "not-a-jwt"):
            response = self.client.get(
                "/documents",
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(response.status_code, 401)

    def test_logout_clears_session_and_csrf_cookies(self):
        token = _token()
        csrf_token = create_csrf_token(token)
        self.client.cookies.set("session", token)
        self.client.cookies.set("csrf_token", csrf_token)
        response = self.client.post(
            "/auth/logout",
            headers={"X-CSRF-Token": csrf_token},
        )

        self.assertEqual(response.status_code, 200)
        cookies = response.headers.get_list("set-cookie")
        self.assertTrue(any(value.startswith("session=") and "Max-Age=0" in value for value in cookies))
        self.assertTrue(any(value.startswith("csrf_token=") and "Max-Age=0" in value for value in cookies))

    def test_production_rejects_insecure_cookie_configuration(self):
        with patch.dict(
            os.environ,
            {"APP_ENV": "production", "AUTH_COOKIE_SECURE": "false"},
        ), patch(
            "app.authenticate_user",
            return_value={
                "user_id": "synthetic-user",
                "organization_id": "synthetic-org",
                "email": "test@example.invalid",
            },
        ):
            response = self.client.post(
                "/auth/login",
                json={"email": "test@example.invalid", "password": "synthetic-password"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["detail"], "Authentication is not configured.")

class PrivacyApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app, raise_server_exceptions=False)
        self.environment = patch.dict(
            os.environ,
            {
                "AUTH_JWT_SECRET": TEST_SECRET,
                "AUTH_JWT_ISSUER": "https://identity.example.invalid/",
                "AUTH_JWT_AUDIENCE": "document-ai-api",
                "AUTH_COOKIE_SECURE": "false",
            },
        )
        self.environment.start()
        self.headers = {"Authorization": f"Bearer {_token()}"}

    def tearDown(self):
        self.environment.stop()
        self.client.close()

    def test_rejects_requests_without_identity(self):
        response = self.client.get("/documents")
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "A valid sign-in is required.")

    def test_rejects_placeholder_authentication_configuration(self):
        with patch.dict(
            os.environ,
            {"AUTH_JWT_SECRET": "replace-with-at-least-32-random-bytes"},
        ):
            response = self.client.get(
                "/documents",
                headers={"Authorization": f"Bearer {_token()}"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "Authentication is not configured.",
        )

    def test_authenticates_secure_session_cookie(self):
        self.client.cookies.set("__Host-session", _token())
        with patch("app.list_accessible_documents", return_value=[]):
            response = self.client.get("/documents")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"documents": []})

    def test_rejects_access_to_another_organizations_document_before_rag(self):
        with patch("app.get_accessible_document_ids", return_value=None), patch(
            "app.generate_answer"
        ) as generate:
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={"question": "Summarize this", "document_ids": ["other-doc"]},
            )

        self.assertEqual(response.status_code, 404)
        generate.assert_not_called()

    def test_rejects_access_to_another_users_conversation_before_rag(self):
        with patch("app.get_accessible_document_ids", return_value=["doc-1"]), patch(
            "app.get_conversation", return_value=None
        ), patch("app.generate_answer") as generate:
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "Summarize this",
                    "document_ids": ["doc-1"],
                    "conversation_id": CONVERSATION_ID,
                },
            )

        self.assertEqual(response.status_code, 404)
        generate.assert_not_called()

    def test_rag_follow_up_uses_only_the_selected_session_history(self):
        session_a = CONVERSATION_ID
        session_b = "650000000000000000000002"
        history_a = [
            {"role": "user", "content": "Summarize the uploaded policy."},
            {"role": "assistant", "content": "It covers leave and exceptions."},
        ]
        with patch(
            "app.get_conversation",
            side_effect=lambda session_id, user: (
                {"session_id": session_id} if session_id in {session_a, session_b} else None
            ),
        ), patch(
            "app.get_conversation_context",
            side_effect=lambda session_id, user: history_a if session_id == session_a else [],
        ), patch(
            "app.get_accessible_document_ids",
            return_value=["doc-1"],
        ), patch(
            "app.generate_answer",
            return_value={"answer": "The exceptions are listed in section 4.", "sources": []},
        ) as generate, patch("app.add_exchange"):
            first = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "What are its exceptions?",
                    "document_ids": ["doc-1"],
                    "session_id": session_a,
                },
            )
            second = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "What are its exceptions?",
                    "document_ids": ["doc-1"],
                    "session_id": session_b,
                },
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(generate.call_args_list[0].kwargs["conversation_history"], history_a)
        self.assertEqual(generate.call_args_list[1].kwargs["conversation_history"], [])
        self.assertEqual(first.json()["session_id"], session_a)
        self.assertEqual(second.json()["session_id"], session_b)

    def test_conflicting_session_identifiers_are_rejected(self):
        response = self.client.post(
            "/chat",
            headers=self.headers,
            json={
                "question": "Continue this chat.",
                "session_id": CONVERSATION_ID,
                "conversation_id": "650000000000000000000002",
            },
        )

        self.assertEqual(response.status_code, 400)

    def test_conversation_read_and_delete_are_owner_scoped(self):
        with patch("app.get_conversation", return_value=None), patch(
            "app.delete_conversation", return_value=False
        ):
            read = self.client.get(
                f"/conversations/{CONVERSATION_ID}", headers=self.headers
            )
            deleted = self.client.delete(
                f"/conversations/{CONVERSATION_ID}", headers=self.headers
            )

        self.assertEqual(read.status_code, 404)
        self.assertEqual(deleted.status_code, 404)

    def test_owner_can_rename_conversation(self):
        with patch("app.update_conversation_title") as rename:
            response = self.client.patch(
                f"/conversations/{CONVERSATION_ID}",
                headers=self.headers,
                json={"title": "Policy follow-up"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["title"], "Policy follow-up")
        rename.assert_called_once_with(
            CONVERSATION_ID,
            "Policy follow-up",
            UserContext(user_id="user-1", organization_id="org-1"),
        )

    def test_another_users_conversation_cannot_be_renamed(self):
        with patch(
            "app.update_conversation_title",
            side_effect=ValueError("Conversation not found"),
        ):
            response = self.client.patch(
                f"/conversations/{CONVERSATION_ID}",
                headers=self.headers,
                json={"title": "Unauthorized edit"},
            )

        self.assertEqual(response.status_code, 404)

    def test_owner_can_delete_conversation_history(self):
        with patch("app.delete_conversation", return_value=True) as delete:
            response = self.client.delete(
                f"/conversations/{CONVERSATION_ID}", headers=self.headers
            )

        self.assertEqual(response.status_code, 200)
        delete.assert_called_once()
        self.assertEqual(
            delete.call_args.args[1],
            UserContext(user_id="user-1", organization_id="org-1"),
        )

    def test_safe_error_response_and_diagnostic_logs_do_not_echo_input(self):
        secret = "synthetic-test-secret-never-log"
        with patch("app.create_conversation", return_value={"_id": ObjectId(CONVERSATION_ID)}), patch(
            "app.get_accessible_document_ids", return_value=["doc-1"]
        ), patch(
            "app.generate_answer", side_effect=RuntimeError(secret)
        ), patch("app.add_exchange") as save_exchange, self.assertLogs(
            "app", level=logging.ERROR
        ) as captured:
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={"question": "What is the process?", "document_ids": ["doc-1"]},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "The assistant could not process the request.",
        )
        self.assertNotIn(secret, response.text)
        self.assertNotIn(secret, "\n".join(captured.output))
        save_exchange.assert_not_called()

    def test_sensitive_question_is_redacted_before_storage_and_answering(self):
        question = "Send a copy to test.person@example.invalid"
        created = {"_id": ObjectId(CONVERSATION_ID)}
        with patch("app.get_accessible_document_ids", return_value=["doc-1"]), patch(
            "app.create_conversation", return_value=created
        ), patch(
            "app.generate_answer",
            return_value={"answer": "Done.", "sources": []},
        ) as generate, patch("app.add_exchange") as save_exchange:
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={"question": question, "document_ids": ["doc-1"]},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(generate.call_args.kwargs["question"], "Send a copy to [REDACTED_EMAIL]")
        self.assertEqual(
            save_exchange.call_args.kwargs["question"],
            "Send a copy to [REDACTED_EMAIL]",
        )
        self.assertEqual(response.json()["answer"], "Done.")

    def test_normal_rag_question_answering_remains_available(self):
        with patch("app.get_accessible_document_ids", return_value=["doc-1"]), patch(
            "app.create_conversation",
            return_value={"_id": ObjectId(CONVERSATION_ID)},
        ), patch(
            "app.generate_answer",
            return_value={
                "answer": "The policy takes effect immediately.",
                "sources": [{"document_id": "doc-1", "chunk_id": "chunk-1"}],
            },
        ) as generate, patch("app.add_exchange"):
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "When does the policy take effect?",
                    "document_ids": ["doc-1"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "The policy takes effect immediately.")
        self.assertEqual(response.json()["sources"][0]["document_id"], "doc-1")
        self.assertEqual(response.json()["conversation_id"], CONVERSATION_ID)
        generate.assert_called_once_with(
            question="When does the policy take effect?",
            document_ids=["doc-1"],
            top_k=8,
            conversation_history=[],
            thread_id=CONVERSATION_ID,
        )

    def test_general_question_does_not_require_or_access_uploaded_documents(self):
        with patch("app.get_accessible_document_ids") as access_documents, patch(
            "app.create_conversation",
            return_value={"_id": ObjectId(CONVERSATION_ID)},
        ), patch(
            "app.generate_general_answer",
            return_value={"answer": "A DC motor converts direct-current electrical energy into mechanical rotation.", "sources": []},
        ) as generate, patch("app.generate_answer") as generate_rag, patch(
            "app.add_exchange"
        ):
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={"question": "What is a DC motor?"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(response.json()["conversation_id"], CONVERSATION_ID)
        generate.assert_called_once_with(
            question="What is a DC motor?",
            conversation_history=[],
        )
        generate_rag.assert_not_called()
        access_documents.assert_not_called()

    def test_document_context_can_be_explicitly_disabled(self):
        with patch("app.get_accessible_document_ids") as access_documents, patch(
            "app.create_conversation",
            return_value={"_id": ObjectId(CONVERSATION_ID)},
        ), patch(
            "app.generate_general_answer",
            return_value={"answer": "A general answer.", "sources": []},
        ) as generate, patch("app.aggregate_employee_records") as aggregate, patch(
            "app.add_exchange"
        ):
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "What is a DC motor?",
                    "document_ids": ["doc-1"],
                    "use_documents": False,
                },
            )

        self.assertEqual(response.status_code, 200)
        generate.assert_called_once_with(
            question="What is a DC motor?",
            conversation_history=[],
        )
        aggregate.assert_not_called()
        access_documents.assert_not_called()

    def test_document_context_requires_at_least_one_document_when_enabled(self):
        response = self.client.post(
            "/chat",
            headers=self.headers,
            json={
                "question": "Summarize the PDF.",
                "use_documents": True,
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json()["detail"],
            "Select at least one document or turn off document context.",
        )

    def test_rejects_unsupported_document_extensions(self):
        with patch("app.process_document") as process:
            response = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": ("notes.txt", b"not a PDF", "text/plain")},
            )
        self.assertEqual(response.status_code, 400)
        process.assert_not_called()

    def test_csv_employee_count_uses_all_authorized_files_instead_of_top_k(self):
        selected_ids = ["csv-1", "pdf-2"]
        authorized_files = [
            {"document_id": "csv-1", "filename": "employees.csv", "file_type": "csv"},
            {"document_id": "pdf-2", "filename": "roster.pdf", "file_type": "pdf"},
        ]
        with patch(
            "app.get_accessible_document_ids",
            return_value=selected_ids,
        ), patch(
            "app.get_accessible_documents",
            return_value=authorized_files,
        ) as access_files, patch(
            "app.aggregate_employee_records",
            return_value={
                "answer": "Counted 10 unique employee records.",
                "sources": [
                    {"document_id": "csv-1", "filename": "employees.csv"},
                    {"document_id": "pdf-2", "filename": "roster.pdf"},
                ],
            },
        ) as aggregate, patch("app.generate_answer") as semantic_rag, patch(
            "app.get_conversation",
            return_value={"session_id": CONVERSATION_ID},
        ), patch(
            "app.get_conversation_context",
            return_value=[],
        ), patch(
            "app.create_conversation",
            return_value={"_id": ObjectId(CONVERSATION_ID), "session_id": CONVERSATION_ID},
        ), patch("app.add_exchange"):
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "Tell total no. of employees present in the company",
                    "document_ids": selected_ids,
                    "use_documents": True,
                    "session_id": CONVERSATION_ID,
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Counted 10 unique employee records.")
        access_files.assert_called_once_with(
            selected_ids,
            UserContext(user_id="user-1", organization_id="org-1"),
        )
        aggregate.assert_called_once_with(
            "Tell total no. of employees present in the company",
            authorized_files,
        )
        semantic_rag.assert_not_called()

    def test_employee_count_rejects_unauthorized_document_before_aggregation(self):
        with patch(
            "app.get_accessible_document_ids",
            return_value=None,
        ), patch("app.aggregate_employee_records") as aggregate:
            response = self.client.post(
                "/chat",
                headers=self.headers,
                json={
                    "question": "How many employees are there?",
                    "document_ids": ["other-tenant-file"],
                    "use_documents": True,
                },
            )

        self.assertEqual(response.status_code, 404)
        aggregate.assert_not_called()

    def test_csv_upload_is_validated_registered_and_available_as_a_document(self):
        with patch(
            "app.process_document",
            return_value={
                "document_id": "csv-doc",
                "filename": "employees.csv",
                "file_type": "csv",
                "records": 2,
                "chunks": 2,
            },
        ) as process, patch("app.register_document") as register:
            response = self.client.post(
                "/documents",
                headers=self.headers,
                files={
                    "file": (
                        "employees.csv",
                        b"employee_id,name\nE1,Ada\n",
                        "text/csv",
                    )
                },
            )

        self.assertEqual(response.status_code, 200)
        process.assert_called_once()
        register.assert_called_once_with(
            "csv-doc",
            "employees.csv",
            UserContext(user_id="user-1", organization_id="org-1"),
            pages=None,
            chunks=2,
            byte_size=len(b"employee_id,name\nE1,Ada\n"),
        )

    def test_validated_pdf_upload_is_registered_for_the_authenticated_tenant(self):
        with patch(
            "app.process_document",
            return_value={
                "document_id": "doc-1",
                "filename": "report.pdf",
                "pages": 1,
                "chunks": 1,
            },
        ) as process, patch("app.register_document") as register:
            response = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": ("report.pdf", b"%PDF-1.4\nsynthetic", "application/pdf")},
            )

        self.assertEqual(response.status_code, 200)
        process.assert_called_once()
        register.assert_called_once_with(
            "doc-1",
            "report.pdf",
            UserContext(user_id="user-1", organization_id="org-1"),
            pages=1,
            chunks=1,
            byte_size=len(b"%PDF-1.4\nsynthetic"),
        )

    def test_rejects_pdf_uploads_over_the_configured_limit(self):
        with patch("app.MAX_UPLOAD_BYTES", 8), patch("app.process_document") as process:
            response = self.client.post(
                "/documents",
                headers=self.headers,
                files={"file": ("report.pdf", b"%PDF-1.4 synthetic", "application/pdf")},
            )

        self.assertEqual(response.status_code, 413)
        process.assert_not_called()


class RetrievalRegressionTests(unittest.TestCase):
    def test_retrieval_returns_only_chunks_from_the_requested_document(self):
        requested = {
            "embedding": [1.0, 0.0],
            "text": "synthetic authorized result",
            "metadata": {},
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "report.pdf",
        }
        unrequested = {
            "embedding": [0.0, 1.0],
            "text": "synthetic other-tenant result",
            "metadata": {},
            "document_id": "other-doc",
            "chunk_id": "chunk-2",
            "filename": "other.pdf",
        }
        with patch.object(
            retrieval_service,
            "load_document_embeddings",
            return_value=[requested, unrequested],
        ):
            results = retrieval_service.retrieve_documents(
                query_embedding=[1.0, 0.0],
                document_ids=["doc-1"],
                top_k=1,
            )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["document_id"], "doc-1")
        self.assertEqual(results[0]["text"], "synthetic authorized result")


class PrivacyPipelineTests(unittest.TestCase):
    def test_document_access_query_requires_user_and_organization_ownership(self):
        class Collection:
            query = None

            def find(self, query, projection):
                self.query = query
                return [{"document_id": "doc-1"}]

        collection = Collection()
        user = UserContext(user_id="user-1", organization_id="org-1")
        with patch(
            "services.document_access_service._collection",
            return_value=collection,
        ):
            authorized = get_accessible_document_ids(["doc-1"], user)

        self.assertEqual(authorized, ["doc-1"])
        self.assertEqual(collection.query["owner_id"], "user-1")
        self.assertEqual(collection.query["organization_id"], "org-1")

    def test_question_and_retrieved_context_are_redacted_before_bedrock(self):
        raw_email = "private.person@example.invalid"
        chunk = {
            "score": 0.9,
            "text": f"Contact {raw_email} for assistance.",
            "metadata": {},
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "report.pdf",
        }
        fake_embeddings = SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0]))
        fake_model = SimpleNamespace(
            invoke=Mock(return_value=SimpleNamespace(
                content=f"The contact address is {raw_email}."
            ))
        )
        with patch.object(chat_service, "embeddings", fake_embeddings), patch.object(
            chat_service, "retrieve_documents", return_value=[chunk]
        ), patch.object(chat_service, "llm", fake_model), self.assertLogs(
            "services.chat_service", level=logging.INFO
        ) as captured:
            result = chat_service.generate_answer(
                f"Please email {raw_email}",
                ["doc-1"],
            )

        self.assertNotIn(raw_email, result["answer"])
        self.assertNotIn(raw_email, "\n".join(captured.output))
        self.assertNotIn(raw_email, fake_embeddings.embed_query.call_args.args[0])
        self.assertNotIn(raw_email, fake_model.invoke.call_args.args[0][1][1])

    def test_document_text_is_masked_before_embedding_and_storage(self):
        raw_email = "document.owner@example.invalid"
        document = SimpleNamespace(page_content=f"Owner: {raw_email}", metadata={})
        page = object()
        with patch(
            "services.document_service.process_pdf",
            return_value={
                "document_id": "doc-1",
                "pages": [page],
                "chunks": [document],
            },
        ), patch(
            "services.document_service.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ) as embed, patch("services.document_service.upload_pdf"), patch(
            "services.document_service.upload_chunk"
        ) as upload_chunk:
            process_document(b"%PDF-synthetic", "report.pdf")

        self.assertEqual(document.page_content, "Owner: [REDACTED_EMAIL]")
        self.assertEqual(embed.call_args.args[0][0].page_content, "Owner: [REDACTED_EMAIL]")
        self.assertEqual(upload_chunk.call_args.args[2]["text"], "Owner: [REDACTED_EMAIL]")

    def test_conversation_database_queries_are_user_and_organization_scoped(self):
        class Collection:
            query = None

            def find_one(self, query):
                self.query = query
                return None

            def delete_one(self, query):
                self.query = query
                return SimpleNamespace(deleted_count=0)

        collection = Collection()
        user = UserContext(user_id="user-1", organization_id="org-1")
        with patch(
            "services.conversation_service.get_conversations_collection",
            return_value=collection,
        ):
            self.assertIsNone(get_conversation(CONVERSATION_ID, user))
            self.assertEqual(collection.query["owner_id"], "user-1")
            self.assertEqual(collection.query["organization_id"], "org-1")
            self.assertFalse(delete_conversation(CONVERSATION_ID, user))
            self.assertEqual(collection.query["owner_id"], "user-1")
            self.assertEqual(collection.query["organization_id"], "org-1")


if __name__ == "__main__":
    unittest.main()
