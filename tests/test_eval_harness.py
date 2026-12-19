import json
from pathlib import Path

from eval.build_corpus import QA_PATH, main as build_corpus
from eval.run_eval import load_questions, run


ROOT = Path(__file__).resolve().parents[1]


def test_eval_dataset_has_exactly_100_grounded_questions():
    if not QA_PATH.exists():
        build_corpus()
    questions = load_questions()
    assert len(questions) == 100
    assert all(row["evidence_snippet"] for row in questions)
    assert all(row["source_filename"].endswith(".pdf") for row in questions)
    assert all(row["question"] != row["evidence_snippet"] for row in questions)


def test_eval_runner_writes_measured_recall_and_latency():
    summary = run()
    assert summary["question_count"] == 100
    assert 0.0 <= summary["recall_at_5"] <= 1.0
    assert 0.0 <= summary["recall_at_3"] <= 1.0
    assert summary["retrieval_latency_ms"]["p50"] > 0
    assert summary["retrieval_latency_ms"]["p95"] >= summary["retrieval_latency_ms"]["p50"]
    assert summary["ragas_faithfulness"]["measured"] is False
    saved = json.loads((ROOT / "results" / "retrieval_eval.json").read_text(encoding="utf-8"))
    assert saved["recall_at_5"] == summary["recall_at_5"]
    assert saved["hits_at_5"] == summary["hits_at_5"]
