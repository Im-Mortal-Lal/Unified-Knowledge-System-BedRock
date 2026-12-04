#!/usr/bin/env python3
"""Merge the measured K=8 evidence-focused cell into experiment artifacts."""

import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def metric_cell(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "N/A"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, default=Path("evaluation"))
    args = parser.parse_args()
    directory = args.evaluation_dir

    main_results_path = directory / "improvement_experiment_results.json"
    candidate_path = directory / "evidence_focused_k8_results.json"
    main_results = json.loads(main_results_path.read_text(encoding="utf-8"))
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    if main_results["dataset_sha256"] != candidate["dataset_sha256"]:
        raise RuntimeError("K=8 candidate was run against a different dataset.")
    if main_results["run_id"] != candidate["existing_experiment_run_id"]:
        raise RuntimeError("K=8 candidate does not match the current experiment run.")
    results_by_id = {
        item["question_id"]: item for item in candidate["results"]
    }
    if len(results_by_id) != len(candidate["results"]):
        raise RuntimeError("K=8 candidate contains duplicate question IDs.")

    main_results["evidence_focused_prompt_k8"] = candidate["results"]
    main_results["evidence_focused_prompt_k8_aggregate"] = candidate["aggregate"]
    main_results_path.write_text(
        json.dumps(main_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    comparison_path = directory / "baseline_vs_improved.csv"
    metric_fields, metric_rows = read_csv(comparison_path)
    metric_rows = [
        row for row in metric_rows
        if row["configuration"] != "evidence_focused_prompt_k8"
    ]
    metric = candidate["aggregate"]
    candidate_row = {
        key: str(value) if value is not None else ""
        for key, value in metric.items()
    }
    insertion = next(
        (index for index, row in enumerate(metric_rows)
         if row["configuration"] == "retrieval_k3"),
        len(metric_rows),
    )
    metric_rows.insert(insertion, candidate_row)
    write_csv(comparison_path, metric_fields, metric_rows)

    failure_path = directory / "failure_analysis.csv"
    failure_fields, failure_rows = read_csv(failure_path)
    failure_columns = (
        "evidence_focused_k8_score",
        "evidence_focused_k8_faithfulness",
        "evidence_focused_k8_retrieved_chunk_ids",
        "evidence_focused_k8_analysis",
        "evidence_focused_k8_notes",
    )
    for column in failure_columns:
        if column not in failure_fields:
            failure_fields.append(column)
    for row in failure_rows:
        item = results_by_id[row["question_id"]]
        row.update({
            "evidence_focused_k8_score": item.get("answer_score"),
            "evidence_focused_k8_faithfulness": item.get("faithfulness_score"),
            "evidence_focused_k8_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in item.get("retrieved_chunks", [])
            ),
            "evidence_focused_k8_analysis": (
                "unanswerable_or_source_limitation_overclaim"
                if item.get("correct_refusal") is False
                else "no_annotated_gold_hit_annotation_completeness_unverified"
                if item.get("precision_at_k") == 0
                else "low_answer_score_review_retrieval_and_generation"
                if item.get("answer_score") is not None and item["answer_score"] <= 2
                else "low_quote_verified_faithfulness_requires_review"
                if item.get("faithfulness_score") is not None
                and item["faithfulness_score"] < 0.5
                else "no_automated_failure_detected"
            ),
            "evidence_focused_k8_notes": item.get("evaluation_notes", ""),
        })
    write_csv(failure_path, failure_fields, failure_rows)

    manual_path = directory / "manual_review.csv"
    manual_fields, manual_rows = read_csv(manual_path)
    manual_columns = (
        "evidence_focused_k8_answer",
        "evidence_focused_k8_retrieved_chunk_ids",
        "evidence_focused_k8_automated_score",
        "evidence_focused_k8_quote_verified_faithfulness",
    )
    for column in manual_columns:
        if column not in manual_fields:
            manual_fields.append(column)
    for row in manual_rows:
        item = results_by_id[row["question_id"]]
        row.update({
            "evidence_focused_k8_answer": item.get("actual_answer") or "",
            "evidence_focused_k8_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in item.get("retrieved_chunks", [])
            ),
            "evidence_focused_k8_automated_score": item.get("answer_score"),
            "evidence_focused_k8_quote_verified_faithfulness": item.get(
                "faithfulness_score"
            ),
        })
    write_csv(manual_path, manual_fields, manual_rows)

    report_path = directory / "improvement_report.md"
    report = report_path.read_text(encoding="utf-8")
    table_row = (
        f"| evidence_focused_prompt_k8 | {metric['successful_executions']}/"
        f"{metric['question_count']} | "
        f"{metric_cell(metric['answer_correctness_mean'])} "
        f"(n={metric['answer_score_denominator']}) | "
        f"{metric_cell(metric['faithfulness_proportion'])} "
        f"({metric['faithfulness_supported_claims']}/"
        f"{metric['faithfulness_total_claims']}) | "
        f"{metric_cell(metric['precision_at_k'])} "
        f"({metric['precision_hits']}/{metric['precision_denominator']}) | "
        f"{metric_cell(metric['recall_at_k'])} "
        f"({metric['recall_hits']}/{metric['recall_denominator']}) | "
        f"{metric['correct_refusals']}/{metric['refusal_question_denominator']} | "
        f"{metric_cell(metric['mean_latency_seconds'])} / "
        f"{metric_cell(metric['median_latency_seconds'])} / "
        f"{metric_cell(metric['p95_latency_seconds'])} |"
    )
    retrieval_marker = "| retrieval_k3 |"
    if retrieval_marker not in report:
        raise RuntimeError("Experiment report is missing the retrieval result table.")
    report = report.replace(retrieval_marker, table_row + "\n" + retrieval_marker)
    k5_results = main_results["evidence_focused_prompt_k5"]
    k5_citation_count = sum(
        len(item.get("citation_labels") or []) for item in k5_results
    )
    k5_citation_answers = sum(
        any(source.get("citation_label") for source in item.get("returned_sources", []))
        for item in k5_results
    )
    k5_invalid_count = sum(
        len(item.get("invalid_citation_labels") or []) for item in k5_results
    )
    k5_citation_line = (
        f"- evidence_focused_prompt_k5: {k5_citation_count} source-label citations "
        f"across {k5_citation_answers} labeled-source answers; {k5_invalid_count} "
        "labels did not map to a returned source."
    )
    k8_citation_line = (
        f"- evidence_focused_prompt_k8: {metric['citation_count']} source-label "
        f"citations across {metric['citation_source_answers']} labeled-source "
        f"answers; {metric['invalid_citation_count']} labels did not map to a returned source."
    )
    report = report.replace(
        k5_citation_line,
        k5_citation_line + "\n" + k8_citation_line,
    )
    report = report.replace(
        "## Human review and limitations",
        "The additional evidence-focused K=8 cell scored "
        f"{metric['answer_correctness_mean']:.3f}/5 "
        f"({metric['answer_score_denominator']} answers), with quote-verified "
        f"faithfulness {metric['faithfulness_supported_claims']}/"
        f"{metric['faithfulness_total_claims']} and correct refusal "
        f"{metric['correct_refusals']}/{metric['refusal_question_denominator']}. "
        "It produced zero invalid source labels, but the score and refusal results "
        "do not support promoting it over the existing-prompt K=8 configuration "
        "without human review.\n\n## Human review and limitations",
    )
    report_path.write_text(report, encoding="utf-8")
    print(
        f"Merged {len(results_by_id)} evidence-focused K=8 results into "
        f"{directory}; baseline evaluation artifacts were not changed."
    )


if __name__ == "__main__":
    main()
