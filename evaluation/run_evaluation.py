#!/usr/bin/env python3
"""Run grounded evaluation through the project's configured RAG service."""

import argparse
import csv
import getpass
import hashlib
import json
import math
import re
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import requests
from services import chat_service, retrieval_service
from services.auth_service import UserContext
from services.document_access_service import get_accessible_document_ids


TOP_K = 5
SYSTEM_JUDGE_PROMPT = """You are an evaluation judge. Use only the expected answer,
the expected evidence, and the retrieved passages provided. Do not use outside
knowledge. Assess the generated answer against the expected answer. Give an
integer correctness score from 0 to 5 using: 0 irrelevant/incorrect; 1 mostly
incorrect; 2 partially correct with major omissions; 3 generally correct but
incomplete; 4 correct with minor omissions; 5 complete and correct. For
unanswerable cases, award a high score only if the answer clearly admits that
the requested information cannot be established from the available passages.
For ambiguous cases, check that the answer identifies the ambiguity or gives
the expected alternatives.

Score context relevance from 0 to 5 based on how much the retrieved passages
directly help answer the question. Score answer relevance from 0 to 5 based on
whether the answer directly addresses the question. Score answer completeness
from 0 to 5 based on coverage of the expected answer's material facts. For
unanswerable questions, completeness is high only when the answer correctly
states that the information is unavailable.

Assess every verifiable factual claim in the generated answer. Return claims
as objects with statement, supported (boolean), and evidence_quote. A supported
claim must be entailed by a quote copied verbatim from one of the retrieved
passages; otherwise mark it unsupported and use an empty evidence_quote. If
there are no factual claims, return an empty claims list. Set correct_refusal
true only when an unanswerable question is appropriately refused, otherwise
false. Return one JSON object only with integer keys answer_score,
context_relevance_score, answer_relevance_score, answer_completeness_score
(each 0 through 5), plus rationale, claims, correct_refusal."""


def normalized_words(text):
    return " ".join(re.findall(r"\w+", text.casefold(), flags=re.UNICODE))


def response_text(response):
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
    raise TypeError("Provider returned unsupported response content")


def safe_error(exc):
    message = str(exc)
    message = re.sub(r"mongodb(?:\+srv)?://\S+", "[REDACTED_MONGO_URI]", message, flags=re.I)
    message = re.sub(r"\bAKIA[0-9A-Z]{16}\b", "[REDACTED_AWS_KEY]", message)
    message = re.sub(
        r"(?i)(aws_access_key_id|aws_secret_access_key|secretaccesskey|"
        r"sessiontoken|password|token)\s*[:=]\s*\S+",
        r"\1=[REDACTED]",
        message,
    )
    message = re.sub(r"arn:aws:[^\s,]+", "[REDACTED_AWS_ARN]", message, flags=re.I)
    message = re.sub(r"\b\d{12}\b", "[REDACTED_ACCOUNT]", message)
    message = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[REDACTED_EMAIL]", message, flags=re.I)
    message = re.sub(r"https?://[^\s/@:]+:[^\s/@]+@", "https://[REDACTED]@", message, flags=re.I)
    message = re.sub(r"\s+", " ", message).strip()
    return f"{type(exc).__name__}: {message[:1200]}"


def load_dataset(path):
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("The evaluation dataset is empty")
    required = {
        "question_id",
        "question",
        "expected_answer",
        "category",
        "is_answerable",
        "supporting_document_id",
        "supporting_passages",
    }
    if not required.issubset(rows[0]):
        raise ValueError("The dataset is missing required columns")
    ids = [row["question_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Question IDs must be unique")
    for row in rows:
        if row["is_answerable"].lower() not in {"true", "false"}:
            raise ValueError(f"Invalid is_answerable value for {row['question_id']}")
    return rows


def authenticate_evaluation_user(api_base_url):
    parsed_url = urlparse(api_base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("--api-base-url must be an HTTP(S) URL")
    if parsed_url.username or parsed_url.password:
        raise ValueError("--api-base-url must not contain credentials")

    email = input("Evaluation account email: ").strip()
    password = getpass.getpass("Evaluation account password: ")
    if not email or not password:
        raise RuntimeError("An evaluation account email and password are required")

    with requests.Session() as session:
        try:
            login = session.post(
                f"{api_base_url.rstrip('/')}/auth/login",
                json={"email": email, "password": password},
                timeout=30,
            )
            if login.status_code != 200:
                raise RuntimeError(
                    f"Application sign-in failed (HTTP {login.status_code})"
                )
            identity_response = session.get(
                f"{api_base_url.rstrip('/')}/auth/me",
                timeout=30,
            )
            identity_response.raise_for_status()
            identity = identity_response.json()
            if not all(
                isinstance(identity.get(key), str) and identity[key].strip()
                for key in ("user_id", "organization_id")
            ):
                raise RuntimeError("Application returned an invalid authenticated identity")

            documents_response = session.get(
                f"{api_base_url.rstrip('/')}/documents",
                timeout=30,
            )
            documents_response.raise_for_status()
            documents = documents_response.json().get("documents")
            if not isinstance(documents, list):
                raise RuntimeError("Application returned an invalid document listing")
            accessible_ids = {
                item.get("document_id")
                for item in documents
                if isinstance(item, dict)
            }
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Could not authenticate with the evaluation API: {type(exc).__name__}"
            ) from None
        finally:
            password = ""

    return (
        UserContext(
            user_id=identity["user_id"],
            organization_id=identity["organization_id"],
        ),
        accessible_ids,
    )


def resolve_authorized_documents(document_ids, user, accessible_ids):
    missing = sorted(set(document_ids) - accessible_ids)
    if missing:
        raise RuntimeError(
            "One or more selected documents are not listed for the authenticated user: "
            + ", ".join(missing)
        )
    accessible = get_accessible_document_ids(document_ids, user)
    if accessible is None:
        raise RuntimeError(
            "One or more selected documents are not accessible to the authenticated user"
        )
    return accessible


def prepare_gold_evidence(rows, indexed_chunks):
    normalized_chunks = {
        chunk["chunk_id"]: normalized_words(chunk["text"])
        for chunk in indexed_chunks
    }
    evidence_by_question = {}
    validation_errors = {}
    for row in rows:
        passages = [
            phrase.strip()
            for phrase in row["supporting_passages"].split("||")
            if phrase.strip()
        ]
        matched_ids = set()
        missing = []
        for passage in passages:
            target = normalized_words(passage)
            found = {
                chunk_id
                for chunk_id, text in normalized_chunks.items()
                if target and target in text
            }
            if found:
                matched_ids.update(found)
            else:
                missing.append(passage)
        evidence_by_question[row["question_id"]] = {
            "passages": passages,
            "chunk_ids": sorted(matched_ids),
            "missing_passages": missing,
        }
        if row["is_answerable"].lower() == "true" and (not passages or missing):
            validation_errors[row["question_id"]] = missing or [
                "Answerable question has no supporting passage"
            ]
    return evidence_by_question, validation_errors


def judge_answer(row, answer, chunks):
    payload = {
        "question": row["question"],
        "expected_answer": row["expected_answer"],
        "answerable": row["is_answerable"].lower() == "true",
        "category": row["category"],
        "expected_evidence": [
            phrase.strip()
            for phrase in row["supporting_passages"].split("||")
            if phrase.strip()
        ],
        "generated_answer": answer,
        "retrieved_passages": [
            {
                "document_id": chunk["document_id"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
            }
            for chunk in chunks
        ],
    }
    response = chat_service.llm.invoke(
        [
            ("system", SYSTEM_JUDGE_PROMPT),
            ("human", json.dumps(payload, ensure_ascii=False)),
        ]
    )
    raw = response_text(response).strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    judgment = json.loads(raw)
    score_fields = (
        "answer_score",
        "context_relevance_score",
        "answer_relevance_score",
        "answer_completeness_score",
    )
    scores = {}
    for field in score_fields:
        value = judgment.get(field)
        if type(value) is not int or not 0 <= value <= 5:
            raise ValueError(f"Judge returned an invalid {field}")
        scores[field] = value
    claims = judgment.get("claims")
    if not isinstance(claims, list):
        raise ValueError("Judge returned invalid factual claims")
    joined_context = normalized_words(" ".join(chunk["text"] for chunk in chunks))
    checked_claims = []
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("statement"), str):
            raise ValueError("Judge returned an invalid factual claim")
        quote = claim.get("evidence_quote", "")
        quote_found = bool(
            isinstance(quote, str)
            and quote
            and normalized_words(quote) in joined_context
        )
        checked_claims.append(
            {
                "statement": claim["statement"],
                "supported": bool(claim.get("supported")) and quote_found,
                "evidence_quote": quote if quote_found else "",
                "judge_evidence_quote": quote if isinstance(quote, str) else "",
                "evidence_quote_verified": quote_found,
                "judge_marked_supported": bool(claim.get("supported")),
            }
        )
    correct_refusal = judgment.get("correct_refusal")
    if not isinstance(correct_refusal, bool):
        raise ValueError("Judge returned invalid correct_refusal")
    supported_count = sum(claim["supported"] for claim in checked_claims)
    faithfulness = (
        supported_count / len(checked_claims)
        if checked_claims
        else None
    )
    return {
        **scores,
        "answer_score_type": "automated_llm_judge",
        "rationale": str(judgment.get("rationale", "")),
        "claims": checked_claims,
        "factual_claim_count": len(checked_claims),
        "supported_claim_count": supported_count,
        "faithfulness_score": faithfulness,
        "correct_refusal": correct_refusal
        if row["is_answerable"].lower() == "false"
        else None,
    }


def run_question(
    row,
    run_id,
    selected_document_ids,
    evidence,
    answer_function=None,
    top_k=TOP_K,
):
    captured = {}
    timing = {}
    original_retrieve = chat_service.retrieve_documents
    original_embeddings = chat_service.embeddings
    original_llm = chat_service.llm
    original_embed_query = original_embeddings.embed_query
    original_invoke = original_llm.invoke

    def measured_embedding(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_embed_query(*args, **kwargs)
        finally:
            timing["embedding_seconds"] = time.perf_counter() - started

    def measured_retrieval(*args, **kwargs):
        started = time.perf_counter()
        try:
            retrieved = original_retrieve(*args, **kwargs)
            captured["chunks"] = retrieved
            return retrieved
        finally:
            timing["retrieval_seconds"] = time.perf_counter() - started

    def measured_generation(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_invoke(*args, **kwargs)
        finally:
            timing["generation_seconds"] = time.perf_counter() - started

    chat_service.embeddings = SimpleNamespace(embed_query=measured_embedding)
    chat_service.retrieve_documents = measured_retrieval
    chat_service.llm = SimpleNamespace(invoke=measured_generation)
    started = time.perf_counter()
    try:
        answer_result = (answer_function or chat_service.generate_answer)(
            question=row["question"],
            document_ids=selected_document_ids,
            top_k=top_k,
        )
        elapsed = time.perf_counter() - started
    except Exception as exc:
        elapsed = time.perf_counter() - started
        return {
            "run_id": run_id,
            "question_id": row["question_id"],
            "question": row["question"],
            "category": row["category"],
            "execution_status": "timeout" if "timeout" in type(exc).__name__.lower() else "failed",
            "retrieval_result": "RAG request failed before completion",
            "retrieved_chunks": captured.get("chunks", []),
            "actual_answer": None,
            "answer_score": None,
            "faithfulness_score": None,
            "latency_seconds": elapsed,
            "phase_timings_seconds": timing,
            "error": safe_error(exc),
            "evaluation_notes": "Generation/retrieval failure; no answer score was assigned.",
            "expected_answer": row["expected_answer"],
            "expected_evidence": evidence,
        }
    finally:
        chat_service.embeddings = original_embeddings
        chat_service.retrieve_documents = original_retrieve
        chat_service.llm = original_llm

    chunks = captured.get("chunks", [])
    gold_ids = set(evidence["chunk_ids"])
    ranked_relevance = [
        chunk["chunk_id"] in gold_ids
        for chunk in chunks
    ]
    source_labels = {
        source.get("citation_label")
        for source in answer_result.get("sources", [])
        if source.get("citation_label")
    }
    citation_labels = re.findall(r"\[(S\d+)\]", answer_result["answer"])
    invalid_citation_labels = sorted(set(citation_labels) - source_labels)
    retrieved_gold_ids = sorted(
        gold_ids.intersection(chunk["chunk_id"] for chunk in chunks)
    )
    evidence_validation = evidence["missing_passages"]
    retrieval_precision = (
        len(retrieved_gold_ids) / top_k
        if gold_ids and not evidence_validation
        and top_k > 0
        else None
    )
    retrieval_recall = (
        len(retrieved_gold_ids) / len(gold_ids)
        if gold_ids and not evidence_validation
        else None
    )
    relevant_rank_count = sum(ranked_relevance)
    context_precision = (
        sum(
            sum(ranked_relevance[:rank]) / rank
            for rank, is_relevant in enumerate(ranked_relevance, start=1)
            if is_relevant
        ) / len(gold_ids)
        if gold_ids and not evidence_validation
        else None
    )
    retrieved_chunks = [
        {
            "document_id": chunk["document_id"],
            "chunk_id": chunk["chunk_id"],
            "filename": chunk.get("filename"),
            "page": chunk.get("metadata", {}).get("page"),
            "page_label": chunk.get("metadata", {}).get("page_label"),
            "cosine_similarity": chunk.get("score"),
            "text": chunk.get("text"),
            "gold_evidence_chunk": chunk["chunk_id"] in gold_ids,
        }
        for chunk in chunks
    ]
    notes = []
    if evidence_validation:
        notes.append("Ground-truth evidence validation failed; retrieval metrics excluded.")
    if not chunks:
        retrieval_label = "0 chunks; no evidence retrieved"
    elif gold_ids and not evidence_validation:
        retrieval_label = (
            f"{len(chunks)} chunks; gold evidence {len(retrieved_gold_ids)}/"
            f"{len(gold_ids)}; P@{top_k}={retrieval_precision:.3f}; "
            f"R@{top_k}={retrieval_recall:.3f}"
        )
    else:
        retrieval_label = (
            f"{len(chunks)} chunks; relevance ground truth unavailable; "
            f"P@{top_k}=N/A; R@{top_k}=N/A"
        )
    try:
        judgment = judge_answer(row, answer_result["answer"], chunks)
    except Exception as exc:
        judgment = {
            "answer_score": None,
            "context_relevance_score": None,
            "answer_relevance_score": None,
            "answer_completeness_score": None,
            "answer_score_type": "automated_llm_judge",
            "rationale": None,
            "claims": None,
            "factual_claim_count": None,
            "supported_claim_count": None,
            "faithfulness_score": None,
            "correct_refusal": None,
        }
        notes.append(f"Automated judge failed: {safe_error(exc)}")

    return {
        "run_id": run_id,
        "question_id": row["question_id"],
        "question": row["question"],
        "category": row["category"],
        "top_k": top_k,
        "execution_status": "success",
        "retrieval_result": retrieval_label,
        "retrieved_chunks": retrieved_chunks,
        "gold_evidence_chunk_ids": sorted(gold_ids),
        "retrieved_gold_chunk_ids": retrieved_gold_ids,
        "precision_at_k": retrieval_precision,
        "recall_at_k": retrieval_recall,
        "context_precision": context_precision,
        "context_recall": retrieval_recall,
        "context_relevance_score": judgment["context_relevance_score"],
        "answer_relevance_score": judgment["answer_relevance_score"],
        "answer_completeness_score": judgment["answer_completeness_score"],
        "actual_answer": answer_result["answer"],
        "returned_sources": answer_result.get("sources", []),
        "citation_labels": citation_labels,
        "invalid_citation_labels": invalid_citation_labels,
        "answer_score": judgment["answer_score"],
        "answer_score_type": judgment["answer_score_type"],
        "faithfulness_score": judgment["faithfulness_score"],
        "factual_claim_count": judgment["factual_claim_count"],
        "supported_claim_count": judgment["supported_claim_count"],
        "claim_assessments": judgment["claims"],
        "judge_rationale": judgment["rationale"],
        "correct_refusal": judgment["correct_refusal"],
        "latency_seconds": elapsed,
        "retrieved_relevant_chunk_count": relevant_rank_count,
        "phase_timings_seconds": timing,
        "error": None,
        "evaluation_notes": " ".join(notes),
        "expected_answer": row["expected_answer"],
        "expected_evidence": evidence,
    }


def mean(values):
    return statistics.mean(values) if values else None


def percentile_95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def fmt(value, digits=3):
    return "N/A" if value is None else f"{value:.{digits}f}"


def summarize(run_id, rows, results, dataset_sha, docs, chunks_per_doc, top_k=TOP_K):
    successful = [item for item in results if item["execution_status"] == "success"]
    scored = [item for item in successful if item.get("answer_score") is not None]
    faithfulness = [
        item["faithfulness_score"]
        for item in successful
        if item.get("faithfulness_score") is not None
    ]
    faithfulness_claims = [
        item
        for item in successful
        if item.get("factual_claim_count") is not None
    ]
    supported_claims_total = sum(
        item["supported_claim_count"] for item in faithfulness_claims
    )
    factual_claims_total = sum(
        item["factual_claim_count"] for item in faithfulness_claims
    )
    latencies = [item["latency_seconds"] for item in successful]
    evaluated_retrieval = [
        item for item in successful if item.get("precision_at_k") is not None
    ]
    precision_numerator = sum(len(item["retrieved_gold_chunk_ids"]) for item in evaluated_retrieval)
    precision_denominator = top_k * len(evaluated_retrieval)
    recall_numerator = precision_numerator
    recall_denominator = sum(len(item["gold_evidence_chunk_ids"]) for item in evaluated_retrieval)
    unanswerable = [row for row in rows if row["is_answerable"].lower() == "false"]
    refusal_results = {
        item["question_id"]: item.get("correct_refusal")
        for item in successful
        if item.get("correct_refusal") is not None
    }
    latency_p95 = percentile_95(latencies) if len(latencies) >= 20 else None
    scores = {score: sum(item["answer_score"] == score for item in scored) for score in range(6)}
    status_counts = {}
    for item in results:
        status_counts[item["execution_status"]] = status_counts.get(item["execution_status"], 0) + 1
    category_counts = {}
    for row in rows:
        category_counts[row["category"]] = category_counts.get(row["category"], 0) + 1
    failed = len(results) - len(successful)
    judge_failed = sum(
        item["execution_status"] == "success" and item.get("answer_score") is None
        for item in results
    )
    low_scoring = [
        item
        for item in scored
        if item["answer_score"] <= 2
    ]
    low_score_categories = {}
    for item in low_scoring:
        low_score_categories[item["category"]] = (
            low_score_categories.get(item["category"], 0) + 1
        )
    refusals = sum(value is True for value in refusal_results.values())
    summary = [
        "# RAG Evaluation Summary",
        "",
        f"- Evaluation run ID: `{run_id}`",
        f"- Run timestamp (UTC): `{datetime.now(timezone.utc).isoformat()}`",
        f"- Dataset SHA-256: `{dataset_sha}`",
        f"- Test questions: {len(rows)}; successful RAG executions: {len(successful)}; failed/timeouts: {failed}.",
        f"- Live accessible document IDs used: {', '.join(docs)}.",
        f"- Indexed chunks loaded: {', '.join(f'{doc_id}: {count}' for doc_id, count in chunks_per_doc.items())}.",
        f"- Project architecture verified from source: FastAPI chat route calls `services.chat_service.generate_answer`; query and document embeddings use Amazon Bedrock Titan Text Embeddings v1; embeddings and redacted chunks are stored in Amazon S3; MongoDB stores document ownership and conversations; retrieval is in-process cosine similarity over cached S3 chunk vectors, top K={top_k}; there is no reranker in the production path; generation uses the configured Amazon Bedrock Chat model.",
        "- This runner invokes the same backend `generate_answer` service with authorized live document IDs, instruments the actual embedding/retrieval/generation calls, and does not mock the RAG model or retrieval. It does not include HTTP middleware, conversation persistence, browser, or network round-trip overhead in per-question latency.",
        "- The test set is grounded in one live accessible secondary literature-survey PDF. There are not enough accessible documents to validate actual cross-document retrieval; two cross-document cases are still run against the available corpus and their correct target is to acknowledge the unavailable primary-source documents.",
        "",
        "## Methodology",
        "",
        f"- Retrieval K: {top_k}. For answerable questions, expected evidence passages are matched against the indexed source chunks before execution; P@K uses exact annotated evidence-chunk IDs divided by K, and Recall@K uses retrieved annotated evidence-chunk IDs divided by all annotated evidence-chunk IDs for that question. This is a closed, passage-level gold set, not a claim that every semantically relevant chunk in the corpus was exhaustively labeled. Unanswerable and cross-document-unavailable questions have no complete relevant-chunk gold set and are excluded from both metrics.",
        "- Expected answers and verbatim support passages are recorded in `test_dataset.csv`; the runner verifies each answerable support passage against the live indexed chunk cache. Invalid/missing annotations are excluded from retrieval metrics and noted.",
        f"- Answer correctness is an automated LLM-judge score (0-5), not a manual score. Judge model: `{chat_service.CHAT_MODEL_ID}`; it is the same configured Bedrock model used for generation, with no provider/model substitution. The fixed prompt is in `run_evaluation.py`. Self-judging may introduce bias; the claim/evidence output is retained for independent review. No independent human review was performed for this run.",
        "- Faithfulness is supported factual claims divided by judged verifiable factual claims. A claim is counted as supported only if the judge marks it supported and its cited evidence quote is found verbatim (after whitespace/punctuation normalization) in the retrieved passages. No claims yields N/A. The judge is not an independent human verifier.",
        "- Latency is wall-clock duration around the backend question-to-answer `generate_answer` call, including embedding, S3-backed retrieval (including cold cache load for the first question), and generation, excluding the additional judge call and API/HTTP/conversation persistence overhead. Embedding, retrieval, and generation phase times are also recorded when those phases complete.",
        "- P95 is reported only when at least 20 RAG executions succeed (nearest-rank definition). Missing scores are excluded, with denominators stated below.",
        "",
        "## Aggregate Results",
        "",
        f"- RAG execution status counts: `{json.dumps(status_counts, sort_keys=True)}`.",
        f"- Correctness: average {fmt(mean([item['answer_score'] for item in scored]))}/5 over {len(scored)} judged answers; {len(successful) - len(scored)} successful answers lacked a judge score. Score distribution (n={len(scored)}): `{json.dumps(scores, sort_keys=True)}`.",
        f"- Faithfulness (aggregate supported claims / total claims): {fmt(supported_claims_total / factual_claims_total if factual_claims_total else None)} ({supported_claims_total}/{factual_claims_total} claims). Mean per-answer score: {fmt(mean(faithfulness))} over {len(faithfulness)} answers with at least one factual claim; N/A for {len(successful) - len(faithfulness)} successful answers.",
        f"- Precision@{top_k}: {fmt(precision_numerator / precision_denominator if precision_denominator else None)} ({precision_numerator}/{precision_denominator}; {len(evaluated_retrieval)} questions with validated evidence).",
        f"- Recall@{top_k}: {fmt(recall_numerator / recall_denominator if recall_denominator else None)} ({recall_numerator}/{recall_denominator} annotated evidence chunks; same {len(evaluated_retrieval)} questions).",
        f"- End-to-end latency: mean {fmt(mean(latencies))} s and median {fmt(statistics.median(latencies) if latencies else None)} s over {len(latencies)} successful executions; P95 {fmt(latency_p95)} s ({len(latencies)} successful samples; minimum 20 required). Failed requests are reported separately and excluded from latency aggregates.",
        f"- Unanswerable/cross-document cases: {len(unanswerable)} questions; correct refusals {refusals}/{len(refusal_results)} judge-assessed cases ({fmt(refusals / len(refusal_results) if refusal_results else None)}). Unassessed refusals: {len(unanswerable) - len(refusal_results)}.",
        f"- Failure rate: {failed}/{len(results)} RAG requests ({fmt(failed / len(results) if results else None)}); judge failures after successful RAG requests: {judge_failed}.",
        f"- Low correctness scores (0-2/5; quality failures, not request failures): {len(low_scoring)}/{len(scored)}; categories `{json.dumps(low_score_categories, sort_keys=True)}`; question IDs: {', '.join(item['question_id'] for item in low_scoring) or 'none'}.",
        f"- Dataset categories: `{json.dumps(category_counts, sort_keys=True)}`.",
        "",
        "## Per-Question Failures and Caveats",
        "",
    ]
    issue_lines = [
        f"- {item['question_id']}: {item['execution_status']}; {item.get('error') or item.get('evaluation_notes')}"
        for item in results
        if item["execution_status"] != "success" or item.get("answer_score") is None
    ]
    summary.extend(issue_lines or ["- No failed RAG requests or judge failures were recorded."])
    summary.extend(
        [
            "",
            "This report describes only the single accessible PDF and the exact live backend configuration at run time. It does not establish cross-document retrieval quality or generalize to other documents, domains, users, or query distributions.",
            "",
        ]
    )
    return "\n".join(summary)


def write_outputs(
    output_dir,
    run_id,
    rows,
    results,
    dataset_sha,
    docs,
    chunks_per_doc,
    top_k=TOP_K,
    total_evaluation_seconds=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "result_recording.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Run ID",
                "Question ID",
                "Retrieval result",
                "Answer score",
                "Faithfulness score",
                "Latency (s)",
                "Error/notes",
            ]
        )
        for item in results:
            writer.writerow(
                [
                    item["run_id"],
                    item["question_id"],
                    item["retrieval_result"],
                    item.get("answer_score") if item.get("answer_score") is not None else "N/A",
                    (
                        f"{item['faithfulness_score']:.4f}"
                        if item.get("faithfulness_score") is not None
                        else "N/A"
                    ),
                    f"{item['latency_seconds']:.6f} s",
                    item.get("error") or item.get("evaluation_notes", ""),
                ]
            )
    detail = {
        "run_id": run_id,
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": dataset_sha,
        "configuration": {
            "region": chat_service.AWS_REGION,
            "embedding_model": "amazon.titan-embed-text-v1",
            "generation_and_judge_model": chat_service.CHAT_MODEL_ID,
            "retrieval": "existing in-process cosine similarity over S3 vectors",
            "top_k": top_k,
            "reranker": None,
            "accessible_document_ids": docs,
            "indexed_chunks_per_document": chunks_per_doc,
            "answer_score_type": "automated LLM judge using the configured generation model",
        },
        "questions_total": len(rows),
        "successful_rag_executions": sum(item["execution_status"] == "success" for item in results),
        "total_evaluation_seconds": total_evaluation_seconds,
        "results": results,
    }
    (output_dir / "detailed_results.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "evaluation_summary.md").write_text(
        summarize(run_id, rows, results, dataset_sha, docs, chunks_per_doc, top_k),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--document-id",
        action="append",
        dest="document_ids",
        help="Live document ID from the authenticated /documents endpoint; repeat for multiple documents.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--api-base-url",
        default="http://127.0.0.1:8003",
        help="Running application URL used to authenticate and verify document access.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="Number of retrieved chunks per question (default: 5, the saved baseline).",
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be a positive integer")
    rows = load_dataset(args.dataset)
    run_id = args.run_id or uuid.uuid4().hex
    dataset_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    dataset_document_ids = sorted(
        {
            row["supporting_document_id"]
            for row in rows
            if row["supporting_document_id"]
        }
    )
    requested_ids = args.document_ids or dataset_document_ids
    if not requested_ids:
        raise RuntimeError(
            "No live document IDs were provided. Pass IDs from the authenticated /documents endpoint."
        )
    user, accessible_ids = authenticate_evaluation_user(args.api_base_url)
    selected_document_ids = resolve_authorized_documents(
        requested_ids,
        user,
        accessible_ids,
    )

    chunks_per_doc = {}
    indexed_by_doc = {}
    for document_id in selected_document_ids:
        chunks = retrieval_service.load_document_embeddings(document_id)
        if not chunks:
            raise RuntimeError(
                f"No indexed S3 chunks are available for document {document_id}; no RAG questions were run."
            )
        chunks_per_doc[document_id] = len(chunks)
        indexed_by_doc[document_id] = chunks

    for row in rows:
        if row["supporting_document_id"] and row["supporting_document_id"] not in selected_document_ids:
            raise RuntimeError(
                f"Supporting document for {row['question_id']} was not selected."
            )
    all_chunks = [
        chunk
        for document_chunks in indexed_by_doc.values()
        for chunk in document_chunks
    ]
    evidence_by_question, validation_errors = prepare_gold_evidence(rows, all_chunks)
    if validation_errors:
        issues = "; ".join(
            f"{question_id}: {len(messages)} evidence annotation(s) not found"
            for question_id, messages in validation_errors.items()
        )
        raise RuntimeError(
            f"Dataset ground-truth evidence did not validate against live chunks; no questions were run. {issues}"
        )

    # Evidence validation above is deliberately outside measured request latency.
    # Restore the application's normal cold in-memory cache before the first run.
    retrieval_service.clear_document_cache()
    results = []
    evaluation_started = time.perf_counter()
    for row in rows:
        result = run_question(
            row,
            run_id,
            selected_document_ids,
            evidence_by_question[row["question_id"]],
            top_k=args.top_k,
        )
        results.append(result)
        print(
            f"{row['question_id']}: {result['execution_status']}; "
            f"{result['latency_seconds']:.3f}s; "
            f"answer_score={result.get('answer_score', 'N/A')}",
            flush=True,
        )
    write_outputs(
        args.output_dir,
        run_id,
        rows,
        results,
        dataset_sha,
        selected_document_ids,
        chunks_per_doc,
        args.top_k,
        time.perf_counter() - evaluation_started,
    )
    print(
        f"Completed {len(rows)} RAG executions; "
        f"{sum(item['execution_status'] == 'success' for item in results)} succeeded; "
        f"outputs: {args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
