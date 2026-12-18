import os
import unittest
from unittest.mock import patch

os.environ.setdefault("BUCKET_NAME", "synthetic-test-bucket")
os.environ.setdefault("STORAGE_BACKEND", "s3")

from langchain_core.documents import Document
from pypdf.errors import PdfReadError

from services.document_service import InvalidDocumentError, process_document
from services.s3_service import upload_pdf


class DocumentIngestionTests(unittest.TestCase):
    def test_pdf_storage_helper_uploads_original_pdf(self):
        with patch("services.s3_service._get_s3_client") as get_client:
            put_object = get_client.return_value.put_object
            upload_pdf(b"%PDF-synthetic", "pdf-doc")

        self.assertEqual(put_object.call_args.kwargs["Key"], "documents/pdf-doc.pdf")
        self.assertEqual(put_object.call_args.kwargs["Body"], b"%PDF-synthetic")
        self.assertEqual(
            put_object.call_args.kwargs["ContentType"],
            "application/pdf",
        )

    def test_csv_rows_are_chunked_embedded_and_stored_in_s3(self):
        content = (
            "employee_id,name,department,location\n"
            "E001,Ada Lovelace,Engineering,London\n"
            "E002,Grace Hopper,Engineering,New York\n"
        ).encode()
        with patch(
            "services.document_service.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ) as embed, patch(
            "services.s3_service.upload_original_document"
        ) as upload_original, patch(
            "services.document_service.upload_chunk"
        ) as upload_chunk:
            result = process_document(content, "employees.csv")

        self.assertEqual(result["file_type"], "csv")
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["chunks"], 1)
        self.assertIn("employee_id: E001", embed.call_args.args[0][0].page_content)
        self.assertIn("employee_id: E002", embed.call_args.args[0][0].page_content)
        upload_original.assert_called_once()
        self.assertEqual(upload_original.call_args.args[2:], ("employees.csv", "text/csv"))
        self.assertEqual(upload_chunk.call_count, 1)

    def test_pdf_still_uses_existing_extraction_and_embedding_path(self):
        page = Document(page_content="Employee ID  Name  Department\nE001  Ada  Engineering")
        with patch(
            "services.document_service.process_pdf",
            return_value={
                "document_id": "pdf-doc",
                "pages": [page],
                "chunks": [page],
            },
        ), patch(
            "services.document_service.generate_embeddings",
            return_value=[[0.1, 0.2]],
        ), patch("services.document_service.upload_pdf") as upload_pdf, patch(
            "services.document_service.upload_chunk"
        ):
            result = process_document(b"%PDF-synthetic", "employees.pdf")

        self.assertEqual(result["document_id"], "pdf-doc")
        self.assertEqual(result["file_type"], "pdf")
        self.assertEqual(result["pages"], 1)
        upload_pdf.assert_called_once_with(b"%PDF-synthetic", "pdf-doc")

    def test_invalid_csv_is_rejected_before_embedding_or_upload(self):
        with patch("services.document_service.generate_embeddings") as embed:
            with self.assertRaises(InvalidDocumentError):
                process_document(b"\xff", "employees.csv")
            with self.assertRaises(InvalidDocumentError):
                process_document(
                    b"employee_id,name\nE001,Ada,extra\n",
                    "employees.csv",
                )
            with self.assertRaises(InvalidDocumentError):
                process_document(
                    b"employee_id,name,Name\nE001,Ada,Ada Lovelace\n",
                    "employees.csv",
                )
        embed.assert_not_called()

    def test_invalid_pdf_is_reported_as_invalid_document(self):
        with patch(
            "services.document_service.process_pdf",
            side_effect=PdfReadError("invalid"),
        ), patch("services.document_service.generate_embeddings") as embed:
            with self.assertRaises(InvalidDocumentError):
                process_document(b"%PDF-invalid", "employee_roster.pdf")

        embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
