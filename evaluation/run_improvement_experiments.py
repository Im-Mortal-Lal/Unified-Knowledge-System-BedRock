#!/usr/bin/env python3
"""Run controlled retrieval and grounded-generation experiments on live RAG."""

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
import uuid
from pathlib import Path

from services import chat_service, retrieval_service
import run_evaluation


TOP_K_VALUES = (3, 5, 8)
MANUAL_REVIEW_IDS = ("Q002", "Q015", "Q028", "Q030", "Q032", "Q033")


def percentile_95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def average(values):
    return statistics.mean(values) if values else None


def score_results(results, rows, top_k, retrieval_only=False):
    successes = [
        item for item in results
        if item.get("execution_status") == "success"
    ]
    scored = [
        item for item in successes
        if item.get("answer_score") is not None
    ]
    scores = [item["answer_score"] for item in scored]
    claims = [
        claim
        for item in successes
        for claim in (item.get("claim_assessments") or [])
    ]
    supported_claims = sum(bool(claim.get("supported")) for claim in claims)
    valid_retrieval = [
        item for item in successes
        if item.get("precision_at_k") is not None
        and item.get("recall_at_k") is not None
    ]
    precision_hits = sum(
        len(item.get("retrieved_gold_chunk_ids") or [])
        for item in valid_retrieval
    )
    precision_denominator = sum(
        min(top_k, len(item.get("retrieved_chunks") or []))
        for item in valid_retrieval
    )
    recall_denominator = sum(
        len(item.get("gold_evidence_chunk_ids") or [])
        for item in valid_retrieval
    )
    refusals = [
        item for item in successes
        if item.get("correct_refusal") is not None
    ]
    latency_values = [
        item["latency_seconds"]
        for item in successes
        if item.get("latency_seconds") is not None
    ]
    citation_count = sum(
        len(item.get("citation_labels") or [])
        for item in successes
    )
    invalid_citation_count = sum(
        len(item.get("invalid_citation_labels") or [])
        for item in successes
    )
    citation_source_answers = sum(
        any(source.get("citation_label") for source in item.get("returned_sources", []))
        for item in successes
    )
    scores_distribution = {
        str(value): sum(item["answer_score"] == value for item in scored)
        for value in range(6)
    }
    return {
        "configuration": "",
        "top_k": top_k,
        "execution_scope": "retrieval_only" if retrieval_only else "generation_and_retrieval",
        "successful_executions": len(successes),
        "question_count": len(rows),
        "answer_correctness_mean": average(scores),
        "answer_score_denominator": len(scored),
        "answer_score_distribution": json.dumps(scores_distribution, sort_keys=True),
        "faithfulness_supported_claims": supported_claims,
        "faithfulness_total_claims": len(claims),
        "faithfulness_proportion": (
            supported_claims / len(claims) if claims else None
        ),
        "faithfulness_answers_with_claims": sum(
            (item.get("factual_claim_count") or 0) > 0 for item in successes
        ),
        "precision_hits": precision_hits,
        "precision_denominator": precision_denominator,
        "precision_at_k": (
            precision_hits / precision_denominator
            if precision_denominator else None
        ),
        "recall_hits": precision_hits,
        "recall_denominator": recall_denominator,
        "recall_at_k": (
            precision_hits / recall_denominator
            if recall_denominator else None
        ),
        "retrieval_question_denominator": len(valid_retrieval),
        "correct_refusals": sum(item.get("correct_refusal") is True for item in refusals),
        "refusal_question_denominator": len(refusals),
        "correct_refusal_rate": (
            sum(item.get("correct_refusal") is True for item in refusals) / len(refusals)
            if refusals else None
        ),
        "mean_latency_seconds": average(latency_values),
        "median_latency_seconds": (
            statistics.median(latency_values) if latency_values else None
        ),
        "p95_latency_seconds": (
            percentile_95(latency_values) if len(latency_values) >= 20 else None
        ),
        "latency_denominator": len(latency_values),
        "citation_source_answers": citation_source_answers,
        "citation_count": citation_count,
        "invalid_citation_count": invalid_citation_count,
        "mean_retrieval_latency_seconds": average([
            item["retrieval_latency_seconds"]
            for item in successes
            if item.get("retrieval_latency_seconds") is not None
        ]),
        "notes": "",
    }


def retrieval_sweep(rows, selected_document_ids, evidence_by_question):
    results_by_k = {k: [] for k in TOP_K_VALUES}
    from services.privacy_service import redact_sensitive_data

    for row in rows:
        started = time.perf_counter()
        try:
            query_embedding = chat_service.embeddings.embed_query(
                redact_sensitive_data(row["question"])
            )
            embedding_seconds = time.perf_counter() - started
            for top_k in TOP_K_VALUES:
                retrieval_started = time.perf_counter()
                chunks = retrieval_service.retrieve_documents(
                    query_embedding=query_embedding,
                    document_ids=selected_document_ids,
                    top_k=top_k,
                )
                retrieval_seconds = time.perf_counter() - retrieval_started
                evidence = evidence_by_question[row["question_id"]]
                gold_ids = set(evidence["chunk_ids"])
                retrieved_ids = [chunk["chunk_id"] for chunk in chunks]
                hits = sorted(gold_ids.intersection(retrieved_ids))
                has_complete_gold = (
                    row["is_answerable"].lower() == "true"
                    and bool(gold_ids)
                    and not evidence["missing_passages"]
                )
                results_by_k[top_k].append({
                    "run_id": None,
                    "question_id": row["question_id"],
                    "category": row["category"],
                    "execution_status": "success",
                    "answer_score": None,
                    "faithfulness_score": None,
                    "claim_assessments": [],
                    "factual_claim_count": None,
                    "supported_claim_count": None,
                    "correct_refusal": None,
                    "latency_seconds": None,
                    "retrieval_latency_seconds": retrieval_seconds,
                    "embedding_seconds": embedding_seconds,
                    "retrieved_chunks": chunks,
                    "gold_evidence_chunk_ids": sorted(gold_ids),
                    "retrieved_gold_chunk_ids": hits,
                    "precision_at_k": (
                        len(hits) / len(chunks)
                        if has_complete_gold and chunks else None
                    ),
                    "recall_at_k": (
                        len(hits) / len(gold_ids)
                        if has_complete_gold else None
                    ),
                    "error": None,
                    "evaluation_notes": (
                        "Closed exact-passage labels; not exhaustive semantic relevance."
                        if has_complete_gold
                        else "Excluded: no complete answerable gold evidence."
                    ),
                })
        except Exception as exc:
            for top_k in TOP_K_VALUES:
                results_by_k[top_k].append({
                    "run_id": None,
                    "question_id": row["question_id"],
                    "category": row["category"],
                    "execution_status": "failed",
                    "answer_score": None,
                    "claim_assessments": [],
                    "retrieved_chunks": [],
                    "gold_evidence_chunk_ids": evidence_by_question[row["question_id"]]["chunk_ids"],
                    "retrieved_gold_chunk_ids": [],
                    "precision_at_k": None,
                    "recall_at_k": None,
                    "latency_seconds": None,
                    "retrieval_latency_seconds": None,
                    "embedding_seconds": time.perf_counter() - started,
                    "error": run_evaluation.safe_error(exc),
                    "evaluation_notes": "Query embedding or retrieval failed.",
                })
        print(f"Retrieval sweep {row['question_id']} complete", flush=True)
    return results_by_k


def classify_failure(row, result):
    if result.get("execution_status") != "success":
        return "execution_failure"
    if row["is_answerable"].lower() == "false":
        if result.get("correct_refusal") is False:
            return "unanswerable_or_source_limitation_overclaim"
        return "no_automated_failure_detected"
    if result.get("precision_at_k") == 0:
        return "no_annotated_gold_hit_annotation_completeness_unverified"
    if result.get("answer_score") is not None and result["answer_score"] <= 2:
        return "low_answer_score_review_retrieval_and_generation"
    if result.get("faithfulness_score") is not None and result["faithfulness_score"] < 0.5:
        return "low_quote_verified_faithfulness_requires_review"
    return "no_automated_failure_detected"


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def render_report(run_id, dataset_sha, docs, chunks_per_doc, vector_stats,
                  cold_load_seconds, comparison_rows, retrieval_rows,
                  baseline_results, improved_results):
    output = [
        "# RAG Improvement Experiment Report",
        "",
        f"- Experiment run ID: `{run_id}`",
        f"- Fixed dataset SHA-256: `{dataset_sha}`",
        f"- Accessible live documents: {', '.join(docs)}",
        f"- Indexed chunks: {', '.join(f'{doc_id}: {count}' for doc_id, count in chunks_per_doc.items())}",
        f"- Live vector dimensions: {vector_stats['dimensions']}; zero vectors: {vector_stats['zero_vectors']}; duplicate chunk IDs: {vector_stats['duplicate_chunk_ids']}.",
        f"- Cold S3 index/cache load measured separately: {cold_load_seconds:.3f} s; controlled generation runs start with the index warm.",
        f"- Provider configuration: Bedrock embedding `{chat_service.embeddings.model_id}`; generation/judge `{chat_service.CHAT_MODEL_ID}` in `{chat_service.AWS_REGION}`.",
        "",
        "## Controlled experiments",
        "",
        "1. **Retrieval-only K sweep:** K=3, 5, and 8, same fixed question set, unchanged 49 S3 vectors, Bedrock query embeddings, and current cosine ranking. One query embedding per question is reused across K values. No answers are generated in this sweep.",
        "2. **Prompt-only A/B:** Existing prompt versus evidence-focused prompt, both at K=5. Each variant executes the actual configured embedding, retrieval, and generation service on the same questions. Model, temperature, corpus, and retrieval method remain unchanged. The judge is the same configured model as generation.",
        "3. **K-only generation check:** The existing prompt is also run at K=8. Comparing it with the existing-prompt K=5 rerun changes only K.",
        "4. **Baseline reference:** The saved 33-question run is included as historical context. Since model output is stochastic and the run occurred at a different time, only the same-run comparisons are controlled generation comparisons.",
        "",
        "## Results",
        "",
        "| Configuration | Successful | Answer mean /5 (n) | Faithfulness (supported/claims) | Precision@K | Recall@K | Correct refusal | Mean / median / P95 latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in comparison_rows:
        answer = (
            f"{item['answer_correctness_mean']:.3f} (n={item['answer_score_denominator']})"
            if item["answer_correctness_mean"] is not None else "N/A"
        )
        faith = (
            f"{item['faithfulness_proportion']:.3f} "
            f"({item['faithfulness_supported_claims']}/{item['faithfulness_total_claims']})"
            if item["faithfulness_proportion"] is not None else "N/A"
        )
        precision = (
            f"{item['precision_at_k']:.3f} "
            f"({item['precision_hits']}/{item['precision_denominator']})"
            if item["precision_at_k"] is not None else "N/A"
        )
        recall = (
            f"{item['recall_at_k']:.3f} "
            f"({item['recall_hits']}/{item['recall_denominator']})"
            if item["recall_at_k"] is not None else "N/A"
        )
        refusal = (
            f"{item['correct_refusals']}/{item['refusal_question_denominator']}"
            if item["refusal_question_denominator"] else "N/A"
        )
        latency = (
            f"{item['mean_latency_seconds']:.3f} / {item['median_latency_seconds']:.3f} / "
            f"{item['p95_latency_seconds']:.3f}"
            if item["mean_latency_seconds"] is not None
            and item["median_latency_seconds"] is not None
            and item["p95_latency_seconds"] is not None
            else " / ".join(
                f"{item[key]:.3f}" if item[key] is not None else "N/A"
                for key in (
                    "mean_latency_seconds",
                    "median_latency_seconds",
                    "p95_latency_seconds",
                )
            )
        )
        output.append(
            f"| {item['configuration']} | {item['successful_executions']}/"
            f"{item['question_count']} | {answer} | {faith} | {precision} | "
            f"{recall} | {refusal} | {latency} |"
        )
    output.extend([
        "",
        "### Citation reference validation",
        "",
    ])
    for item in comparison_rows:
        if item.get("citation_source_answers"):
            output.append(
                f"- {item['configuration']}: "
                f"{item['citation_count']} source-label citations across "
                f"{item['citation_source_answers']} labeled-source answers; "
                f"{item['invalid_citation_count']} labels did not map to a returned source."
            )
    output.extend([
        "",
        "### Metric denominators and interpretation",
        "",
        "- Correctness is the same-model automated judge's 0–5 score; denominator is the number of successful answers with a judge score. Score distributions and denominators are in `baseline_vs_improved.csv`.",
        "- Faithfulness is supported claims divided by all judge-identified factual claims, where a claim counts as supported only if the judge marked it supported **and** its evidence quote is found in retrieved text after word normalization. Raw judge quotes and quote-validation outcomes are retained in `detailed_results.json`. This is not independent human verification.",
        "- The evidence-focused prompt uses short source labels mapped to the returned chunk IDs. Citation counts and invalid source-label counts are recorded in `baseline_vs_improved.csv`; zero invalid markers does not independently prove that every cited passage entails its sentence.",
        "- Precision@K uses the number of retrieved IDs matching exact annotated support-passage chunks divided by the number of returned chunks for questions with validated, answerable gold evidence. Recall@K divides the same hits by the number of exact-passage-matched gold chunk IDs. The annotations are not exhaustive semantic relevance labels; Q002 shows a retrieved passage that is substantively relevant but is absent from its gold-ID set. Therefore these values are closed-set measurements and may understate semantic relevance.",
        "- Unanswerable and cross-document-unavailable questions are excluded from retrieval precision/recall. Correct refusal is correct refusals divided by cases with an automated refusal judgement.",
        "- Request latency is measured around actual service calls and includes query embedding, S3-backed retrieval, and generation; it excludes judging, HTTP, and conversation persistence. Controlled prompt latencies start with a warm S3 cache. P95 is reported only with at least 20 samples using nearest rank. Cold index load is reported separately.",
        "",
        "## Failure attribution",
        "",
        "See `failure_analysis.csv` for per-question labels and evidence IDs. A zero hit against incomplete exact-passage labels is not called a proven retrieval failure. Unsupported statements are not labeled hallucinations without checking retrieved context. Primary-paper requests remain source limitations because only a secondary survey PDF is indexed.",
        "",
        "## Human review and limitations",
        "",
        "The generation and automated judge use the same Bedrock model (`amazon.nova-lite-v1:0`), so judge scores may be biased toward generated answers. `manual_review.csv` contains actual answers and evidence for six representative questions, with human-assessment fields deliberately left empty and marked pending. No human scores are claimed. Complete independent assessment requires a human reviewer.",
        "",
        "Only one secondary PDF (49 chunks) was accessible. Cross-document retrieval, generalization to other documents, exhaustive semantic precision/recall, and true cold-versus-warm user-facing latency distributions cannot be established from this experiment.",
        "",
        "## Reproduction",
        "",
        "Use the exact command in `README.md`; it runs this script in the existing admin container with the live configured AWS credentials and model. No provider, embedding model, index, or normal user-facing endpoint is substituted.",
        "",
    ])
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--document-id", action="append", dest="document_ids")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    rows = run_evaluation.load_dataset(args.dataset)
    baseline = json.loads(args.baseline_results.read_text(encoding="utf-8"))
    dataset_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if baseline.get("dataset_sha256") != dataset_sha:
        raise RuntimeError("The supplied baseline was not produced from this exact dataset.")
    baseline_by_id = {item["question_id"]: item for item in baseline["results"]}
    if set(baseline_by_id) != {row["question_id"] for row in rows}:
        raise RuntimeError("Baseline and fixed dataset question IDs do not match.")

    run_id = args.run_id or uuid.uuid4().hex
    dataset_docs = sorted({
        row["supporting_document_id"]
        for row in rows
        if row["supporting_document_id"]
    })
    document_ids = args.document_ids or dataset_docs
    if not document_ids:
        raise RuntimeError("Pass at least one live accessible --document-id.")
    selected_document_ids = run_evaluation.resolve_authorized_documents(document_ids)

    retrieval_service.clear_document_cache()
    cold_load_start = time.perf_counter()
    indexed_by_doc = {}
    for document_id in selected_document_ids:
        chunks = retrieval_service.load_document_embeddings(document_id)
        if not chunks:
            raise RuntimeError(f"No indexed chunks were loaded for {document_id}.")
        indexed_by_doc[document_id] = chunks
    cold_load_seconds = time.perf_counter() - cold_load_start
    all_chunks = [
        chunk
        for chunks in indexed_by_doc.values()
        for chunk in chunks
    ]
    evidence_by_question, validation_errors = run_evaluation.prepare_gold_evidence(
        rows,
        all_chunks,
    )
    if validation_errors:
        raise RuntimeError(
            "Live evidence validation failed; no experiment answers were generated: "
            + "; ".join(validation_errors)
        )

    import numpy as np
    dimensions = sorted({len(chunk["embedding"]) for chunk in all_chunks})
    chunk_ids = [chunk["chunk_id"] for chunk in all_chunks]
    vector_stats = {
        "dimensions": dimensions,
        "zero_vectors": sum(
            float(np.linalg.norm(chunk["embedding"])) == 0
            for chunk in all_chunks
        ),
        "duplicate_chunk_ids": len(chunk_ids) - len(set(chunk_ids)),
    }

    sweep_results = retrieval_sweep(
        rows,
        selected_document_ids,
        evidence_by_question,
    )
    retrieval_metric_rows = []
    full_sweep = {}
    for top_k, results in sweep_results.items():
        metric = score_results(results, rows, top_k, retrieval_only=True)
        metric["configuration"] = f"retrieval_k{top_k}"
        metric["notes"] = (
            "Retrieval-only; answer correctness, faithfulness, refusal, and end-to-end "
            "latency are N/A. Retrieval latency is warm-cache."
        )
        retrieval_metric_rows.append(metric)
        full_sweep[str(top_k)] = results

    retrieval_service.clear_document_cache()
    for document_id in selected_document_ids:
        retrieval_service.load_document_embeddings(document_id)

    baseline_prompt_results = []
    improved_prompt_results = []
    k8_prompt_results = []
    for row in rows:
        evidence = evidence_by_question[row["question_id"]]
        baseline_item = run_evaluation.run_question(
            row,
            run_id,
            selected_document_ids,
            evidence,
        )
        baseline_item["prompt_variant"] = "existing"
        baseline_prompt_results.append(baseline_item)
        print(
            f"Prompt A/B {row['question_id']} existing: "
            f"{baseline_item['execution_status']}, "
            f"{baseline_item.get('latency_seconds', 0):.3f}s",
            flush=True,
        )

        improved_item = run_evaluation.run_question(
            row,
            run_id,
            selected_document_ids,
            evidence,
            answer_function=chat_service.generate_evidence_focused_answer,
        )
        improved_item["prompt_variant"] = "evidence_focused"
        improved_prompt_results.append(improved_item)
        print(
            f"Prompt A/B {row['question_id']} evidence_focused: "
            f"{improved_item['execution_status']}, "
            f"{improved_item.get('latency_seconds', 0):.3f}s",
            flush=True,
        )

        k8_item = run_evaluation.run_question(
            row,
            run_id,
            selected_document_ids,
            evidence,
            top_k=8,
        )
        k8_item["prompt_variant"] = "existing_k8"
        k8_prompt_results.append(k8_item)
        print(
            f"Prompt A/B {row['question_id']} existing_k8: "
            f"{k8_item['execution_status']}, "
            f"{k8_item.get('latency_seconds', 0):.3f}s",
            flush=True,
        )

    comparison_rows = []
    historic = score_results(baseline["results"], rows, 5)
    historic["configuration"] = "saved_live_baseline"
    historic["notes"] = "Recorded run; same model judge; first request included cold cache load."
    comparison_rows.append(historic)
    for label, results in (
        ("existing_prompt_k5_rerun", baseline_prompt_results),
        ("evidence_focused_prompt_k5", improved_prompt_results),
    ):
        metric = score_results(results, rows, 5)
        metric["configuration"] = label
        metric["notes"] = (
            "Same-run controlled prompt comparison; warm cache; generation and judge "
            "use the configured same Bedrock model."
        )
        comparison_rows.append(metric)
    k8_metric = score_results(k8_prompt_results, rows, 8)
    k8_metric["configuration"] = "existing_prompt_k8"
    k8_metric["notes"] = (
        "Same-run K-only comparison against existing_prompt_k5_rerun; warm cache; "
        "same configured generation and judge model."
    )
    comparison_rows.append(k8_metric)
    comparison_rows.extend(retrieval_metric_rows)

    baseline_lookup = {item["question_id"]: item for item in baseline_prompt_results}
    improved_lookup = {item["question_id"]: item for item in improved_prompt_results}
    k8_lookup = {item["question_id"]: item for item in k8_prompt_results}
    failure_rows = []
    for row in rows:
        before = baseline_lookup[row["question_id"]]
        after = improved_lookup[row["question_id"]]
        k8_result = k8_lookup[row["question_id"]]
        historical = baseline_by_id[row["question_id"]]
        failure_rows.append({
            "question_id": row["question_id"],
            "category": row["category"],
            "question": row["question"],
            "baseline_saved_score": historical.get("answer_score"),
            "baseline_prompt_rerun_score": before.get("answer_score"),
            "improved_prompt_score": after.get("answer_score"),
            "existing_prompt_k8_score": k8_result.get("answer_score"),
            "baseline_faithfulness": before.get("faithfulness_score"),
            "improved_faithfulness": after.get("faithfulness_score"),
            "existing_prompt_k8_faithfulness": k8_result.get("faithfulness_score"),
            "baseline_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in before.get("retrieved_chunks", [])
            ),
            "improved_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in after.get("retrieved_chunks", [])
            ),
            "existing_prompt_k8_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in k8_result.get("retrieved_chunks", [])
            ),
            "baseline_analysis": classify_failure(row, before),
            "improved_analysis": classify_failure(row, after),
            "existing_prompt_k8_analysis": classify_failure(row, k8_result),
            "baseline_notes": before.get("evaluation_notes", ""),
            "improved_notes": after.get("evaluation_notes", ""),
            "existing_prompt_k8_notes": k8_result.get("evaluation_notes", ""),
        })

    manual_rows = []
    for question_id in MANUAL_REVIEW_IDS:
        row = next(row for row in rows if row["question_id"] == question_id)
        before = baseline_lookup[question_id]
        after = improved_lookup[question_id]
        k8_result = k8_lookup[question_id]
        manual_rows.append({
            "question_id": question_id,
            "category": row["category"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "baseline_answer": before.get("actual_answer") or "",
            "improved_answer": after.get("actual_answer") or "",
            "existing_prompt_k8_answer": k8_result.get("actual_answer") or "",
            "baseline_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in before.get("retrieved_chunks", [])
            ),
            "improved_retrieved_chunk_ids": ";".join(
                chunk["chunk_id"] for chunk in after.get("retrieved_chunks", [])
            ),
            "baseline_automated_score": before.get("answer_score"),
            "improved_automated_score": after.get("answer_score"),
            "baseline_quote_verified_faithfulness": before.get("faithfulness_score"),
            "improved_quote_verified_faithfulness": after.get("faithfulness_score"),
            "existing_prompt_k8_automated_score": k8_result.get("answer_score"),
            "human_review_status": "pending_human_review",
            "human_reviewer": "",
            "human_answer_score_0_to_5": "",
            "human_faithfulness_assessment": "",
            "human_retrieval_relevance_assessment": "",
            "human_notes": "",
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_fields = list(comparison_rows[0].keys())
    write_csv(args.output_dir / "baseline_vs_improved.csv", metric_fields, comparison_rows)
    write_csv(
        args.output_dir / "failure_analysis.csv",
        list(failure_rows[0].keys()),
        failure_rows,
    )
    write_csv(
        args.output_dir / "manual_review.csv",
        list(manual_rows[0].keys()),
        manual_rows,
    )

    detail = {
        "run_id": run_id,
        "run_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_sha256": dataset_sha,
        "baseline_detailed_results_sha256": hashlib.sha256(
            args.baseline_results.read_bytes()
        ).hexdigest(),
        "configuration": {
            "region": chat_service.AWS_REGION,
            "embedding_model": chat_service.embeddings.model_id,
            "generation_and_judge_model": chat_service.CHAT_MODEL_ID,
            "retrieval_method": "existing in-process cosine similarity over S3 chunk vectors",
            "retrieval_k_sweep": list(TOP_K_VALUES),
            "prompt_comparison_k": 5,
            "reranker": None,
            "document_ids": selected_document_ids,
            "chunks_per_document": {
                key: len(value) for key, value in indexed_by_doc.items()
            },
            "vector_stats": vector_stats,
            "cold_s3_cache_load_seconds": cold_load_seconds,
        },
        "retrieval_sweep": full_sweep,
        "existing_prompt_k5": baseline_prompt_results,
        "evidence_focused_prompt_k5": improved_prompt_results,
        "existing_prompt_k8": k8_prompt_results,
    }
    (args.output_dir / "detailed_results.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = render_report(
        run_id,
        dataset_sha,
        selected_document_ids,
        {key: len(value) for key, value in indexed_by_doc.items()},
        vector_stats,
        cold_load_seconds,
        comparison_rows,
        retrieval_metric_rows,
        baseline_prompt_results,
        improved_prompt_results,
    )
    (args.output_dir / "improvement_report.md").write_text(
        report,
        encoding="utf-8",
    )
    print(
        f"Completed {len(rows)} fixed questions: "
        f"{sum(item['execution_status'] == 'success' for item in baseline_prompt_results)} "
        "existing-prompt and "
        f"{sum(item['execution_status'] == 'success' for item in improved_prompt_results)} "
        "evidence-focused and "
        f"{sum(item['execution_status'] == 'success' for item in k8_prompt_results)} "
        f"K=8 existing-prompt executions. Outputs: {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
