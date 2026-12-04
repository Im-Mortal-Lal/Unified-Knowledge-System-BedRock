import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services.employee_aggregation_service import (
    aggregate_employee_records,
    is_employee_count_question,
)


class EmployeeAggregationTests(unittest.TestCase):
    def test_detects_employee_total_and_breakdown_questions(self):
        self.assertTrue(is_employee_count_question(
            "Tell total no. of employees present in the company"
        ))
        self.assertTrue(is_employee_count_question(
            "Give unique employees by department"
        ))
        self.assertTrue(is_employee_count_question(
            "How many staff work at each location?"
        ))
        self.assertFalse(is_employee_count_question("Summarize the employee policy"))

    def test_aggregates_csv_records_across_files_and_deduplicates_employee_ids(self):
        files = {
            "documents/a.csv": (
                "employee_id,name,department,location\n"
                "E001,Ada Lovelace,Engineering,London\n"
                "E002,Grace Hopper,Engineering,New York\n"
            ).encode(),
            "documents/b.csv": (
                "Employee ID,Full Name,Dept,Office\n"
                "E001,Ada Lovelace,Engineering,London\n"
                "E003,Katherine Johnson,Research,London\n"
            ).encode(),
        }
        documents = [
            {
                "document_id": "a",
                "filename": "employees-a.csv",
                "file_type": "csv",
                "storage_key": "documents/a.csv",
            },
            {
                "document_id": "b",
                "filename": "employees-b.csv",
                "file_type": "csv",
                "storage_key": "documents/b.csv",
            },
        ]
        with patch(
            "services.employee_aggregation_service.get_original_document",
            side_effect=lambda key: files[key],
        ) as get_file:
            total = aggregate_employee_records(
                "Tell total no. of employees present in the company",
                documents,
            )
            departments = aggregate_employee_records(
                "How many employees by department?",
                documents,
            )

        self.assertIn("3 uniquely identifiable employee", total["answer"])
        self.assertIn("after deduplicating repeated IDs", total["answer"])
        self.assertEqual(len(total["sources"]), 2)
        self.assertIn("- Engineering: 2", departments["answer"])
        self.assertIn("- Research: 1", departments["answer"])
        self.assertEqual(get_file.call_count, 4)

    def test_deduplicates_pdf_table_records_across_authorized_files(self):
        documents = [
            {
                "document_id": "pdf1",
                "filename": "employee_roster.pdf",
                "file_type": "pdf",
                "storage_key": "documents/pdf1.pdf",
            },
            {
                "document_id": "pdf2",
                "filename": "employee_roster_copy.pdf",
                "file_type": "pdf",
                "storage_key": "documents/pdf2.pdf",
            },
        ]
        pdf_text = (
            "Employee ID    Name    Department    Location\n"
            "E004    Alex Morgan    Finance    Toronto\n"
        )
        with patch(
            "services.employee_aggregation_service.get_original_document",
            return_value=b"pdf bytes",
        ), patch(
            "services.employee_aggregation_service.process_pdf",
            return_value={
                "pages": [SimpleNamespace(page_content=pdf_text)],
                "chunks": [],
            },
        ):
            result = aggregate_employee_records(
                "How many employees are present?",
                documents,
            )

        self.assertIn("1 uniquely identifiable employee", result["answer"])
        self.assertEqual(len(result["sources"]), 2)

    def test_missing_ids_are_reported_as_uncertain_not_hidden(self):
        csv_data = (
            "employee_name,department,location\n"
            "Jordan Lee,Sales,Denver\n"
            "Jordan Lee,Sales,Denver\n"
        ).encode()
        document = {
            "document_id": "staff",
            "filename": "staff.csv",
            "file_type": "csv",
            "storage_key": "documents/staff.csv",
        }
        with patch(
            "services.employee_aggregation_service.get_original_document",
            return_value=csv_data,
        ):
            result = aggregate_employee_records(
                "What is the total employee count?",
                [document],
            )

        self.assertIn("1 uniquely identifiable employee", result["answer"])
        self.assertIn("without a stable employee ID", result["answer"])
        self.assertIn("estimate rather than an exact", result["answer"])

    def test_current_employee_count_excludes_known_inactive_statuses(self):
        csv_data = (
            "employee_id,name,department,status\n"
            "E001,Ada Lovelace,Engineering,Active\n"
            "E002,Grace Hopper,Engineering,Terminated\n"
            "E003,Katherine Johnson,Research,Active\n"
        ).encode()
        document = {
            "document_id": "staff",
            "filename": "employee_roster.csv",
            "file_type": "csv",
            "storage_key": "documents/staff.csv",
        }
        with patch(
            "services.employee_aggregation_service.get_original_document",
            return_value=csv_data,
        ):
            result = aggregate_employee_records(
                "How many employees are currently present?",
                [document],
            )

        self.assertIn("2 uniquely identifiable employee", result["answer"])
        self.assertNotIn("No employment-status field was available", result["answer"])

    def test_rows_without_identifier_or_name_are_excluded_and_reported(self):
        csv_data = (
            "employee_id,department,location\n"
            ",Operations,Denver\n"
        ).encode()
        document = {
            "document_id": "roster",
            "filename": "employee_roster.csv",
            "file_type": "csv",
            "storage_key": "documents/roster.csv",
        }
        with patch(
            "services.employee_aggregation_service.get_original_document",
            return_value=csv_data,
        ):
            result = aggregate_employee_records(
                "Count employees?",
                [document],
            )

        self.assertIn("neither a stable ID nor a name", result["answer"])
        self.assertIn("true total may be higher", result["answer"])

    def test_inconsistent_csv_rows_are_not_partially_counted(self):
        csv_data = (
            "employee_id,name,department\n"
            "E001,Ada Lovelace,Engineering\n"
            "E002,Grace Hopper\n"
        ).encode()
        document = {
            "document_id": "roster",
            "filename": "employee_roster.csv",
            "file_type": "csv",
            "storage_key": "documents/roster.csv",
        }
        with patch(
            "services.employee_aggregation_service.get_original_document",
            return_value=csv_data,
        ):
            result = aggregate_employee_records(
                "How many employees?",
                [document],
            )

        self.assertIn("could not calculate", result["answer"].lower())
        self.assertIn("different number of columns", result["answer"])

    def test_employee_pdf_with_unextractable_records_is_marked_incomplete(self):
        document = {
            "document_id": "employee-pdf",
            "filename": "employee_summary.pdf",
            "file_type": "pdf",
            "storage_key": "documents/employee-pdf.pdf",
        }
        with patch(
            "services.employee_aggregation_service.get_original_document",
            return_value=b"pdf bytes",
        ), patch(
            "services.employee_aggregation_service.process_pdf",
            return_value={
                "pages": [SimpleNamespace(page_content="Employee records are listed below.")],
                "chunks": [],
            },
        ):
            result = aggregate_employee_records(
                "Total employees?",
                [document],
            )

        self.assertIn("could not calculate", result["answer"].lower())
        self.assertIn("no supported table or labeled rows", result["answer"])


if __name__ == "__main__":
    unittest.main()
