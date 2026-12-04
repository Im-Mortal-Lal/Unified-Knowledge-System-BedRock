#!/usr/bin/env python3
"""Run the evidence-focused prompt at K=8 against the live RAG service."""

import argparse
import hashlib
import json
import uuid
from pathlib import Path

from services import chat_service, retrieval_service
import run_evaluation
import run_improvement_experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument(
        "--existing-experiment-results",
        type=Path,
        required=True,
        help="The K=5/K=8 prompt and retrieval sweep results JSON.",
    )
    parser.add_argument("--document-id", action="append", dest="document_ids")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = run_evaluation.load_dataset(args.dataset)
    baseline = json.loads(args.baseline_results.read_text(encoding="utf-8"))
    current_experiment = json.loads(
        args.existing_experiment_results.read_text(encoding="utf-8")
    )
    dataset_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if baseline.get("dataset_sha256") != dataset_sha:
        raise RuntimeError("Baseline detailed results do not match the fixed dataset.")
    if current_experiment.get("dataset_sha256") != dataset_sha:
        raise RuntimeError("Existing experiment results do not match the fixed dataset.")

    requested_ids = args.document_ids or sorted({
        row["supporting_document_id"]
        for row in rows
        if row["supporting_document_id"]
    })
    selected_document_ids = run_evaluation.resolve_authorized_documents(requested_ids)
    retrieval_service.clear_document_cache()
    indexed_chunks = []
    for document_id in selected_document_ids:
        chunks = retrieval_service.load_document_embeddings(document_id)
        if not chunks:
            raise RuntimeError(f"No indexed chunks were loaded for {document_id}.")
        indexed_chunks.extend(chunks)
    evidence_by_question, validation_errors = run_evaluation.prepare_gold_evidence(
        rows,
        indexed_chunks,
    )
    if validation_errors:
        raise RuntimeError(
            "Evidence validation failed; no answers were run: "
            + "; ".join(validation_errors)
        )

    retrieval_service.clear_document_cache()
    for document_id in selected_document_ids:
        retrieval_service.load_document_embeddings(document_id)

    run_id = uuid.uuid4().hex
    results = []
    for row in rows:
        result = run_evaluation.run_question(
            row,
            run_id,
            selected_document_ids,
            evidence_by_question[row["question_id"]],
            answer_function=chat_service.generate_evidence_focused_answer,
            top_k=8,
        )
        result["prompt_variant"] = "evidence_focused_k8"
        results.append(result)
        print(
            f"{row['question_id']}: {result['execution_status']}; "
            f"{result.get('latency_seconds', 0):.3f}s; "
            f"answer_score={result.get('answer_score', 'N/A')}",
            flush=True,
        )

    metric = run_improvement_experiments.score_results(results, rows, 8)
    metric["configuration"] = "evidence_focused_prompt_k8"
    metric["notes"] = (
        "Same-run prompt-only comparison against existing_prompt_k8; warm cache; "
        "same configured generation and judge model."
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detailed = {
        "run_id": run_id,
        "dataset_sha256": dataset_sha,
        "baseline_detailed_results_sha256": hashlib.sha256(
            args.baseline_results.read_bytes()
        ).hexdigest(),
        "existing_experiment_run_id": current_experiment["run_id"],
        "configuration": {
            "region": chat_service.AWS_REGION,
            "embedding_model": chat_service.embeddings.model_id,
            "generation_and_judge_model": chat_service.CHAT_MODEL_ID,
            "retrieval_method": "existing in-process cosine similarity over S3 chunk vectors",
            "top_k": 8,
            "prompt_variant": "evidence_focused",
            "document_ids": selected_document_ids,
        },
        "aggregate": metric,
        "results": results,
    }
    (args.output_dir / "evidence_focused_k8_results.json").write_text(
        json.dumps(detailed, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    run_improvement_experiments.write_csv(
        args.output_dir / "evidence_focused_k8_summary.csv",
        list(metric.keys()),
        [metric],
    )
    print(
        f"Completed {sum(r['execution_status'] == 'success' for r in results)}/"
        f"{len(rows)} evidence-focused K=8 executions; "
        f"answer mean={metric['answer_correctness_mean']}; "
        f"faithfulness={metric['faithfulness_supported_claims']}/"
        f"{metric['faithfulness_total_claims']}; "
        f"citation invalid={metric['invalid_citation_count']}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
