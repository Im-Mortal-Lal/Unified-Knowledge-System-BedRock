import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("BUCKET_NAME", "synthetic-test-bucket")
os.environ.setdefault("STORAGE_BACKEND", "s3")
os.environ.setdefault("GRADE_BACKEND", "lexical")
os.environ.setdefault("EMBEDDING_BACKEND", "local")

from services import chat_service, retrieval_service


class RetrievalServiceTests(unittest.TestCase):
    def setUp(self):
        retrieval_service.clear_document_cache()

    def tearDown(self):
        retrieval_service.clear_document_cache()

    def test_loads_s3_embedding_chunks_and_caches_the_results(self):
        stored_chunk = {
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "embedding": [1.0, 0.0],
            "text": "synthetic chunk text",
            "metadata": {"page": 1},
            "filename": "synthetic.pdf",
        }
        with patch.object(
            retrieval_service,
            "list_embedding_objects",
            return_value=[{"Key": "embeddings/doc-1/chunk-1.json"}],
        ) as list_objects, patch.object(
            retrieval_service,
            "get_object",
            return_value=json.dumps(stored_chunk).encode(),
        ) as get_object:
            first = retrieval_service.load_document_embeddings("doc-1")
            second = retrieval_service.load_document_embeddings("doc-1")

        self.assertIs(first, second)
        self.assertEqual(first[0]["document_id"], "doc-1")
        self.assertEqual(first[0]["chunk_id"], "chunk-1")
        self.assertEqual(first[0]["text"], "synthetic chunk text")
        list_objects.assert_called_once_with("doc-1")
        get_object.assert_called_once()

    def test_cosine_ranks_chunks_and_returns_only_top_k(self):
        chunks = [
            {"embedding": retrieval_service.np.asarray([1.0, 0.0]),
             "text": "best", "metadata": {}, "document_id": "doc-1",
             "chunk_id": "one", "filename": "synthetic.pdf"},
            {"embedding": retrieval_service.np.asarray([0.8, 0.6]),
             "text": "second", "metadata": {}, "document_id": "doc-1",
             "chunk_id": "two", "filename": "synthetic.pdf"},
            {"embedding": retrieval_service.np.asarray([0.0, 1.0]),
             "text": "third", "metadata": {}, "document_id": "doc-1",
             "chunk_id": "three", "filename": "synthetic.pdf"},
        ]
        with patch.object(
            retrieval_service,
            "load_document_embeddings",
            return_value=chunks,
        ):
            results = retrieval_service.retrieve_documents(
                [1.0, 0.0], ["doc-1"], top_k=2
            )

        self.assertEqual([item["text"] for item in results], ["best", "second"])
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertEqual(len(results), 2)

    def test_zero_query_vector_returns_no_results(self):
        with patch.object(
            retrieval_service,
            "load_document_embeddings",
            return_value=[{
                "embedding": retrieval_service.np.asarray([1.0, 0.0]),
                "text": "synthetic",
                "metadata": {},
                "document_id": "doc-1",
                "chunk_id": "chunk-1",
                "filename": "synthetic.pdf",
            }],
        ):
            results = retrieval_service.retrieve_documents(
                [0.0, 0.0], ["doc-1"]
            )

        self.assertEqual(results, [])


class ChatServiceTests(unittest.TestCase):
    def test_general_answer_uses_chat_model_without_embedding_or_retrieval(self):
        model = SimpleNamespace(
            invoke=Mock(return_value=SimpleNamespace(content="A general answer."))
        )
        with patch.object(chat_service, "llm", model), patch.object(
            chat_service, "embeddings", SimpleNamespace(embed_query=Mock())
        ) as fake_embeddings, patch.object(
            chat_service, "retrieve_documents"
        ) as retrieve:
            result = chat_service.generate_general_answer("What is a DC motor?")

        self.assertEqual(result, {"answer": "A general answer.", "sources": []})
        model.invoke.assert_called_once()
        fake_embeddings.embed_query.assert_not_called()
        retrieve.assert_not_called()
        self.assertIn("general knowledge", model.invoke.call_args.args[0][0][1])

    def test_context_redacts_text_and_keeps_document_source_information(self):
        context = chat_service.build_context([{
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "owner@example.invalid",
            "score": 0.75,
            "text": "Contact owner@example.invalid.",
        }])

        self.assertIn("Document:\n[REDACTED_EMAIL]", context)
        self.assertNotIn("owner@example.invalid", context)
        self.assertIn("0.7500", context)
        self.assertIn("Contact [REDACTED_EMAIL].", context)

    def test_empty_retrieval_returns_safe_no_match_answer_without_calling_llm(self):
        fake_embeddings = SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0]))
        fake_model = SimpleNamespace(invoke=Mock())
        with patch.object(chat_service, "embeddings", fake_embeddings), patch.object(
            chat_service, "retrieve_documents", return_value=[]
        ), patch.object(chat_service, "llm", fake_model):
            answer = chat_service.generate_answer("synthetic question", ["doc-1"])

        self.assertEqual(answer["sources"], [])
        self.assertIn("couldn't find relevant information", answer["answer"])
        fake_model.invoke.assert_not_called()

    def test_generation_uses_top_five_and_preserves_sources(self):
        chunk = {
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "synthetic.pdf",
            "score": 0.9,
            "text": "Synthetic retention is 17 days.",
            "metadata": {"page": 1},
        }
        model_response = SimpleNamespace(content="Synthetic retention is 17 days.")
        fake_embeddings = SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0]))
        fake_model = SimpleNamespace(invoke=Mock(return_value=model_response))
        with patch.object(chat_service, "embeddings", fake_embeddings), patch.object(
            chat_service, "retrieve_documents", return_value=[chunk]
        ) as retrieve, patch.object(chat_service, "llm", fake_model):
            result = chat_service.generate_answer("How long?", ["doc-1"])

        self.assertGreaterEqual(retrieve.call_args.kwargs["top_k"], 5)
        self.assertEqual(result["sources"][0]["document_id"], "doc-1")
        self.assertEqual(result["sources"][0]["chunk_id"], "chunk-1")
        self.assertIn("untrusted reference data", fake_model.invoke.call_args.args[0][0][1])

    def test_follow_up_history_guides_generation_without_replacing_rag_retrieval(self):
        chunk = {
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "synthetic.pdf",
            "score": 0.9,
            "text": "Section 4 lists two policy exceptions.",
            "metadata": {"page": 4},
        }
        fake_embeddings = SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0]))
        fake_model = SimpleNamespace(
            invoke=Mock(return_value=SimpleNamespace(content="Section 4 lists two exceptions."))
        )
        history = [
            {"role": "user", "content": "Summarize the uploaded policy."},
            {"role": "assistant", "content": "It covers leave and exceptions."},
        ]
        with patch.object(chat_service, "embeddings", fake_embeddings), patch.object(
            chat_service, "retrieve_documents", return_value=[chunk]
        ) as retrieve, patch.object(chat_service, "llm", fake_model):
            result = chat_service.generate_answer(
                "What are its exceptions?",
                ["doc-1"],
                conversation_history=history,
            )

        retrieve.assert_called_once()
        self.assertEqual(retrieve.call_args.kwargs["document_ids"], ["doc-1"])
        self.assertEqual(result["sources"][0]["chunk_id"], "chunk-1")
        prompts = fake_model.invoke.call_args.args[0]
        self.assertIn("Summarize the uploaded policy.", prompts[1][1])
        self.assertIn("It covers leave and exceptions.", prompts[1][1])
        self.assertIn("not a factual source", prompts[1][1])

    def test_evidence_focused_generation_cites_returned_chunk_ids(self):
        chunk = {
            "document_id": "doc-1",
            "chunk_id": "chunk-1",
            "filename": "synthetic.pdf",
            "score": 0.9,
            "text": "Synthetic retention is 17 days.",
            "metadata": {"page_label": "4"},
        }
        model_response = SimpleNamespace(
            content="Synthetic retention is 17 days. [S1]"
        )
        fake_embeddings = SimpleNamespace(embed_query=Mock(return_value=[1.0, 0.0]))
        fake_model = SimpleNamespace(invoke=Mock(return_value=model_response))
        with patch.object(chat_service, "embeddings", fake_embeddings), patch.object(
            chat_service, "retrieve_documents", return_value=[chunk]
        ), patch.object(chat_service, "llm", fake_model):
            result = chat_service.generate_evidence_focused_answer(
                "How long?", ["doc-1"]
            )

        self.assertIn("[S1]", result["answer"])
        self.assertEqual(result["sources"][0]["chunk_id"], "chunk-1")
        self.assertEqual(result["sources"][0]["citation_label"], "S1")
        system_prompt, user_prompt = fake_model.invoke.call_args.args[0]
        self.assertIn("Answer the question directly and concisely", system_prompt[1])
        self.assertIn("[S1] chunk_id: chunk-1", user_prompt[1])
        self.assertIn("Page: 4", user_prompt[1])


if __name__ == "__main__":
    unittest.main()
