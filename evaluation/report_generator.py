#!/usr/bin/env python3
"""Export measured RAG evaluation results as CSV, JSON, TXT, PDF, and SVG."""

import argparse
import csv
import html
import json
import math
import statistics
import textwrap
from datetime import datetime, timezone
from pathlib import Path


METRIC_SPECS = {
    "context_precision": ("Context Precision (ranked exact-evidence AP)", 1.0),
    "context_recall": ("Context Recall (exact-evidence)", 1.0),
    "precision_at_k": ("Retrieval Precision@K", 1.0),
    "recall_at_k": ("Retrieval Recall@K", 1.0),
    "context_relevance_score": ("Context Relevance (LLM judge)", 5.0),
    "answer_score": ("Answer Correctness (LLM judge)", 5.0),
    "answer_relevance_score": ("Answer Relevance (LLM judge)", 5.0),
    "faithfulness_score": ("Faithfulness (quote-verified claims)", 1.0),
    "unsupported_claim_rate": ("Unsupported Claim Rate (hallucination proxy)", 1.0),
    "answer_completeness_score": ("Answer Completeness (LLM judge)", 5.0),
    "average_response_time_seconds": ("Average Response Time (seconds)", None),
    "total_evaluation_time_seconds": ("Total Evaluation Time (seconds)", None),
    "successful_query_rate": ("Successful Query Rate", 1.0),
}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _average(values):
    clean = [value for value in values if _number(value)]
    return statistics.mean(clean) if clean else None


def _evidence_ids(result):
    evidence = result.get("expected_evidence") or {}
    return set(
        result.get("gold_evidence_chunk_ids")
        or evidence.get("chunk_ids")
        or []
    )


def _retrieval_metrics(result, top_k):
    chunks = result.get("retrieved_chunks") or []
    gold_ids = _evidence_ids(result)
    evidence = result.get("expected_evidence") or {}
    if not gold_ids or evidence.get("missing_passages"):
        return None, None, None, None

    retrieved_ids = [
        chunk.get("chunk_id")
        for chunk in chunks
        if isinstance(chunk, dict)
    ]
    relevant = [chunk_id in gold_ids for chunk_id in retrieved_ids]
    hits = sum(relevant)
    context_precision = (
        sum(
            sum(relevant[:rank]) / rank
            for rank, is_relevant in enumerate(relevant, start=1)
            if is_relevant
        )
        / len(gold_ids)
    )
    context_recall = hits / len(gold_ids)
    precision_at_k = hits / top_k if top_k > 0 else None
    recall_at_k = context_recall
    return context_precision, context_recall, precision_at_k, recall_at_k


def _claims_counts(result):
    claims = result.get("claim_assessments")
    if isinstance(claims, list):
        return len(claims), sum(
            isinstance(claim, dict) and claim.get("supported") is True
            for claim in claims
        )
    total = result.get("factual_claim_count")
    supported = result.get("supported_claim_count")
    if isinstance(total, int) and isinstance(supported, int):
        return total, supported
    return None, None


def _question_metrics(result, top_k):
    values = dict(
        zip(
            ("context_precision", "context_recall", "precision_at_k", "recall_at_k"),
            _retrieval_metrics(result, top_k),
        )
    )

    total_claims, supported_claims = _claims_counts(result)
    values["faithfulness_score"] = result.get("faithfulness_score")
    values["unsupported_claim_rate"] = (
        (total_claims - supported_claims) / total_claims
        if isinstance(total_claims, int) and total_claims > 0
        and isinstance(supported_claims, int)
        else None
    )
    for key in (
        "context_relevance_score",
        "answer_score",
        "answer_relevance_score",
        "answer_completeness_score",
        "latency_seconds",
    ):
        values[key] = result.get(key)
    return values


def build_report(details):
    results = details.get("results")
    if not isinstance(results, list):
        raise ValueError("Evaluation details must contain a results array")
    top_k = int((details.get("configuration") or {}).get("top_k") or 0)
    per_question = []
    for result in results:
        metrics = _question_metrics(result, top_k)
        per_question.append({**result, "metrics": metrics})

    successful = [
        result for result in results
        if result.get("execution_status") == "success"
    ]
    claim_totals = [_claims_counts(result) for result in successful]
    claim_totals = [
        (total, supported)
        for total, supported in claim_totals
        if isinstance(total, int) and isinstance(supported, int)
    ]
    claim_count = sum(total for total, _ in claim_totals)
    supported_count = sum(supported for _, supported in claim_totals)
    unsupported_rate = (
        (claim_count - supported_count) / claim_count
        if claim_count
        else None
    )

    metric_values = {
        key: [question["metrics"].get(key) for question in per_question]
        for key in METRIC_SPECS
    }
    aggregate = {}
    for key, (label, scale) in METRIC_SPECS.items():
        if key == "unsupported_claim_rate":
            value = unsupported_rate
            count = claim_count
        elif key == "average_response_time_seconds":
            value = _average(
                result.get("latency_seconds")
                for result in successful
            )
            count = sum(_number(result.get("latency_seconds")) for result in successful)
        elif key == "total_evaluation_time_seconds":
            value = details.get("total_evaluation_seconds")
            count = 1 if _number(value) else 0
        elif key == "successful_query_rate":
            value = len(successful) / len(results) if results else None
            count = len(results)
        elif key == "faithfulness_score" and claim_count:
            value = supported_count / claim_count
            count = claim_count
        else:
            clean = [item for item in metric_values[key] if _number(item)]
            value = _average(clean)
            count = len(clean)
        aggregate[key] = {
            "label": label,
            "value": value,
            "count": count,
            "scale": scale,
        }

    return {
        "report_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_run_id": details.get("run_id"),
        "source_run_timestamp_utc": details.get("run_timestamp_utc"),
        "dataset_sha256": details.get("dataset_sha256"),
        "configuration": details.get("configuration", {}),
        "questions_total": len(results),
        "successful_queries": len(successful),
        "failed_queries": len(results) - len(successful),
        "metrics": aggregate,
        "claim_denominators": {
            "supported_claims": supported_count,
            "total_claims": claim_count,
        },
        "results": per_question,
    }


def _format(value, digits=3):
    if not _number(value):
        return "N/A (not measured)"
    return f"{value:.{digits}f}"


def _score_lines(report):
    lines = [
        "DOCUMENT AI RAG EVALUATION",
        f"Source run: {report.get('source_run_id') or 'not recorded'}",
        f"Run timestamp (UTC): {report.get('source_run_timestamp_utc') or 'not recorded'}",
        f"Dataset SHA-256: {report.get('dataset_sha256') or 'not recorded'}",
        f"Questions: {report['questions_total']}; successful: {report['successful_queries']}; failed: {report['failed_queries']}",
        "",
        "METRICS (averages across eligible questions unless noted)",
    ]
    for key, metric in report["metrics"].items():
        value = _format(metric["value"], 3)
        if metric["scale"] == 5.0 and metric["value"] is not None:
            value += "/5"
        lines.append(f"- {metric['label']}: {value}; n={metric['count']}")

    claims = report["claim_denominators"]
    lines.extend(
        [
            f"- Quote-verified claims: {claims['supported_claims']}/{claims['total_claims']}; unsupported-claim rate is a hallucination-risk proxy, not a human-confirmed hallucination label.",
            "",
            "METHODOLOGY AND LIMITATIONS",
            "- Retrieval relevance uses the dataset's exact supporting passages resolved to indexed chunk IDs; it is a closed-set proxy, not exhaustive semantic relevance labeling.",
            "- Context Precision is ranked average precision at K: sum of precision at each relevant rank divided by the number of annotated relevant chunks. Context Recall is retrieved annotated chunks divided by annotated relevant chunks.",
            "- Retrieval Precision@K uses annotated relevant hits divided by configured K; unanswerable or unvalidated evidence questions are N/A.",
            "- The generation judge uses the same configured Bedrock model as generation, so relevance, completeness, correctness, and claim support are automated and may be biased.",
            "- Faithfulness requires both a judge-supported claim and a quoted evidence span that verifies against retrieved text. Unsupported quotes are not proof that a claim is false.",
            "- Total evaluation time is only reported when the runner recorded batch wall time. Average response time excludes judging and API/browser overhead.",
            "- This project has no Bedrock Knowledge Base ID or managed Knowledge Bases retrieval path; it uses S3-backed chunk vectors and in-process cosine similarity.",
            "",
            "STRENGTHS",
        ]
    )
    correctness = report["metrics"]["answer_score"]["value"]
    if _number(correctness) and correctness >= 4:
        lines.append(
            f"- Automated answer-correctness mean is {correctness:.2f}/5; treat this as same-model judge evidence, not independent validation."
        )
    success_rate = report["metrics"]["successful_query_rate"]["value"]
    if _number(success_rate) and success_rate == 1:
        lines.append(
            f"- All {report['questions_total']} RAG requests completed successfully in the recorded run."
        )
    recall = report["metrics"]["context_recall"]["value"]
    if _number(recall) and recall >= 0.7:
        lines.append(f"- Exact-evidence context recall is {recall:.1%} on eligible questions.")
    if not any(line.startswith("- ") for line in lines[lines.index("STRENGTHS") + 1:]):
        lines.append("- No measured strengths can be asserted from available metrics.")

    lines.extend(["", "WEAKNESSES"])
    faithfulness = report["metrics"]["faithfulness_score"]["value"]
    if _number(faithfulness) and faithfulness < 0.8:
        lines.append(
            f"- Quote-verified faithfulness is {faithfulness:.1%}; {claims['total_claims'] - claims['supported_claims']}/{claims['total_claims']} judged factual claims lacked verified support."
        )
    if _number(recall) and recall < 0.7:
        lines.append(f"- Exact-evidence recall is {recall:.1%}; some annotated support chunks were not retrieved.")
    missing = [
        metric["label"]
        for metric in report["metrics"].values()
        if metric["value"] is None
    ]
    if missing:
        lines.append("- Not measured in this source run: " + "; ".join(missing) + ".")
    if not any(line.startswith("- ") for line in lines[lines.index("WEAKNESSES") + 1:]):
        lines.append("- No measured weaknesses can be asserted from available metrics.")

    lines.extend(["", "RECOMMENDATIONS"])
    if _number(faithfulness) and faithfulness < 0.8:
        lines.append("- Review unsupported claims and strengthen evidence-constrained generation; confirm changes with independent human review.")
    if _number(recall) and recall < 0.7:
        lines.append("- Audit missed gold chunks and expand relevance labels before changing retrieval settings.")
    if missing:
        lines.append("- Run the approved live evaluation with the extended judge rubric to measure unavailable relevance and completeness metrics.")
    lines.append("- Keep the evaluation dataset and source document IDs/version fixed for repeatable comparisons.")
    return lines


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _write_csv(path, report):
    columns = [
        "run_id", "question_id", "question", "category", "status",
        "context_precision", "context_recall", "precision_at_k", "recall_at_k",
        "context_relevance_score", "answer_score", "answer_relevance_score",
        "faithfulness_score", "unsupported_claim_rate",
        "answer_completeness_score", "latency_seconds",
        "retrieved_chunk_ids", "gold_evidence_chunk_ids",
        "expected_answer", "actual_answer", "error", "evaluation_notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in report["results"]:
            metrics = result["metrics"]
            total_claims, supported_claims = _claims_counts(result)
            unsupported = (
                (total_claims - supported_claims) / total_claims
                if isinstance(total_claims, int) and total_claims > 0
                and isinstance(supported_claims, int)
                else None
            )
            row = {
                "run_id": result.get("run_id"),
                "question_id": result.get("question_id"),
                "question": result.get("question"),
                "category": result.get("category"),
                "status": result.get("execution_status"),
                **metrics,
                "unsupported_claim_rate": unsupported,
                "retrieved_chunk_ids": [
                    chunk.get("chunk_id")
                    for chunk in result.get("retrieved_chunks") or []
                    if isinstance(chunk, dict)
                ],
                "gold_evidence_chunk_ids": sorted(_evidence_ids(result)),
                "expected_answer": result.get("expected_answer"),
                "actual_answer": result.get("actual_answer"),
                "error": result.get("error"),
                "evaluation_notes": result.get("evaluation_notes"),
            }
            writer.writerow({key: _csv_value(row.get(key)) for key in columns})


def _visual_metrics(report):
    items = []
    for key, metric in report["metrics"].items():
        scale = metric["scale"]
        value = metric["value"]
        if scale and _number(value):
            items.append(
                (metric["label"], max(0.0, min(1.0, value / scale)), value, scale)
            )
    return items


def _write_svg(path, report):
    items = _visual_metrics(report)
    width = 900
    row_height = 34
    height = 80 + row_height * len(items)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="34" font-family="Arial" font-size="20" font-weight="bold">Measured RAG Evaluation Metrics</text>',
    ]
    for index, (label, fraction, value, scale) in enumerate(items):
        y = 62 + index * row_height
        out.append(f'<text x="24" y="{y + 16}" font-family="Arial" font-size="13">{html.escape(label)}</text>')
        out.append(f'<rect x="420" y="{y}" width="350" height="20" fill="#e5e7eb"/>')
        out.append(f'<rect x="420" y="{y}" width="{350 * fraction:.2f}" height="20" fill="#2563eb"/>')
        out.append(f'<text x="785" y="{y + 15}" font-family="Arial" font-size="12">{value:.3f}/{scale:g}</text>')
    if not items:
        out.append('<text x="24" y="70" font-family="Arial" font-size="14">No normalized metric values were measured.</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _pdf_literal(text):
    text = str(text).encode("ascii", "replace").decode("ascii")
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pdf_text(x, y, text, size=9):
    return f"BT /F1 {size} Tf {x} {y} Td ({_pdf_literal(text)}) Tj ET\n"


def _pdf_page_stream(lines, chart_items=None):
    stream = ""
    y = 752
    for line in lines:
        if y < 38:
            break
        size = 14 if line.isupper() and len(line) < 70 else 9
        stream += _pdf_text(42, y, line, size)
        y -= 13 if size == 9 else 19
    if chart_items:
        y = 690
        stream += _pdf_text(42, y, "Normalized metrics (each bar is shown against its own scale)", 10)
        y -= 26
        for label, fraction, value, scale in chart_items:
            stream += _pdf_text(42, y + 3, label[:48], 8)
            stream += f"0.85 0.88 0.92 rg 310 {y} 210 11 re f\n"
            stream += f"0.15 0.39 0.92 rg 310 {y} {210 * fraction:.2f} 11 re f\n"
            stream += _pdf_text(530, y + 2, f"{value:.3f}/{scale:g}", 8)
            y -= 23
    return stream.encode("latin-1", "replace")


def _write_pdf(path, report, summary_lines):
    wrapped_summary = []
    for line in summary_lines:
        wrapped_summary.extend(
            textwrap.wrap(line, width=92, subsequent_indent="  ")
            if line
            else [""]
        )
    pages = [(_pdf_page_stream(wrapped_summary),)]
    pages.append((_pdf_page_stream([], _visual_metrics(report)),))
    result_lines = []
    for result in report["results"]:
        metric = result["metrics"]
        qid = result.get("question_id") or "?"
        question = result.get("question") or ""
        p = _format(metric.get("precision_at_k"))
        r = _format(metric.get("recall_at_k"))
        context_relevance = _format(metric.get("context_relevance_score"), 2)
        score = _format(metric.get("answer_score"), 2)
        answer_relevance = _format(metric.get("answer_relevance_score"), 2)
        faithfulness = _format(metric.get("faithfulness_score"))
        completeness = _format(metric.get("answer_completeness_score"), 2)
        latency = _format(metric.get("latency_seconds"), 2)
        entry = (
            f"{qid} | {result.get('execution_status', 'unknown')} | "
            f"Context relevance {context_relevance}/5 | Correctness {score}/5 | "
            f"Answer relevance {answer_relevance}/5 | Completeness {completeness}/5 | "
            f"Faithfulness {faithfulness} | P@K {p} | R@K {r} | {latency}s"
        )
        result_lines.extend(textwrap.wrap(entry + " | " + question, width=100) or [""])
        result_lines.append("")
    for start in range(0, len(result_lines), 50):
        pages.append((_pdf_page_stream(["QUESTION-LEVEL RESULTS", ""] + result_lines[start:start + 50]),))

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    page_refs = []
    for (stream,) in pages:
        page_number = len(objects) + 1
        content_number = page_number + 1
        page_refs.append(f"{page_number} 0 R")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_number} 0 R >>"
            .encode("ascii")
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
    objects[1] = (
        f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_refs)} >>"
        .encode("ascii")
    )
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for index, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode("ascii"))
        output.extend(body)
        output.extend(b"\nendobj\n")
    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(output)


def generate_reports(details_path, output_dir):
    details_path = Path(details_path)
    output_dir = Path(output_dir)
    details = json.loads(details_path.read_text(encoding="utf-8"))
    report = build_report(details)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "evaluation_details.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_csv(output_dir / "evaluation_results.csv", report)
    summary = _score_lines(report)
    (output_dir / "evaluation_summary.txt").write_text(
        "\n".join(summary) + "\n",
        encoding="utf-8",
    )
    _write_svg(output_dir / "evaluation_metrics.svg", report)
    _write_pdf(output_dir / "evaluation_report.pdf", report, summary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = generate_reports(args.details, args.output_dir)
    print(
        f"Exported reports for run {report.get('source_run_id') or 'unknown'} "
        f"({report['questions_total']} questions) to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
