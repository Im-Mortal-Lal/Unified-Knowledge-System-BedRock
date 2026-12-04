import csv
import json
import tempfile
import unittest
from pathlib import Path

from report_generator import build_report, generate_reports


class ReportGeneratorTests(unittest.TestCase):
    def setUp(self):
        self.details = {
            "run_id": "unit-test-run",
            "run_timestamp_utc": "2026-01-01T00:00:00+00:00",
            "dataset_sha256": "test-hash",
            "configuration": {"top_k": 2},
            "results": [
                {
                    "question_id": "Q001",
                    "question": "What is in the source?",
                    "category": "direct_factual",
                    "execution_status": "success",
                    "answer_score": 4,
                    "faithfulness_score": 0.0,
                    "factual_claim_count": 1,
                    "supported_claim_count": 0,
                    "claim_assessments": [{"supported": False}],
                    "latency_seconds": 1.25,
                    "gold_evidence_chunk_ids": ["gold"],
                    "retrieved_chunks": [
                        {"chunk_id": "other"},
                        {"chunk_id": "gold"},
                    ],
                    "expected_evidence": {"chunk_ids": ["gold"], "missing_passages": []},
                },
                {
                    "question_id": "Q002",
                    "question": "Unavailable?",
                    "category": "unanswerable",
                    "execution_status": "failed",
                    "error": "synthetic failure",
                    "retrieved_chunks": [],
                    "expected_evidence": {"chunk_ids": [], "missing_passages": []},
                },
            ],
        }

    def test_metrics_use_measured_values_and_mark_absent_metrics_unavailable(self):
        report = build_report(self.details)
        metrics = report["metrics"]

        self.assertEqual(metrics["context_precision"]["value"], 0.5)
        self.assertEqual(metrics["context_recall"]["value"], 1.0)
        self.assertEqual(metrics["precision_at_k"]["value"], 0.25)
        self.assertEqual(metrics["recall_at_k"]["value"], 1.0)
        self.assertEqual(metrics["answer_score"]["value"], 4.0)
        self.assertEqual(metrics["unsupported_claim_rate"]["value"], 1.0)
        self.assertEqual(metrics["average_response_time_seconds"]["value"], 1.25)
        self.assertEqual(metrics["successful_query_rate"]["value"], 0.5)
        self.assertIsNone(metrics["answer_relevance_score"]["value"])
        self.assertIsNone(metrics["total_evaluation_time_seconds"]["value"])

    def test_exports_question_level_results_and_pdf_graph_without_fake_scores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "details.json"
            output_dir = Path(temp_dir) / "reports"
            source.write_text(json.dumps(self.details), encoding="utf-8")

            report = generate_reports(source, output_dir)

            expected = {
                "evaluation_results.csv",
                "evaluation_details.json",
                "evaluation_summary.txt",
                "evaluation_report.pdf",
                "evaluation_metrics.svg",
            }
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                expected,
            )
            with (output_dir / "evaluation_results.csv").open(
                newline="", encoding="utf-8"
            ) as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(csv_rows[0]["question_id"], "Q001")
            self.assertEqual(csv_rows[0]["context_precision"], "0.5")
            self.assertEqual(csv_rows[0]["answer_relevance_score"], "")
            self.assertTrue(
                (output_dir / "evaluation_report.pdf")
                .read_bytes()
                .startswith(b"%PDF-1.4")
            )
            summary = (output_dir / "evaluation_summary.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("N/A (not measured)", summary)
            self.assertEqual(report["source_run_id"], "unit-test-run")


if __name__ == "__main__":
    unittest.main()
