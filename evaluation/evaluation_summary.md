# RAG Evaluation Summary

- Evaluation run ID: `6c82ee56daad4f93839497e9191300fc`
- Run timestamp (UTC): `2026-10-14T16:54:55.224926+00:00`
- Dataset SHA-256: `afd3c254949e0f6e105f54b839bb25ecb65910e9d1a7f23a5d785015878c0df8`
- Test questions: 33; successful RAG executions: 33; failed/timeouts: 0.
- Live accessible document IDs used: d17299b0-44a2-432f-85cb-806d0c2bdb96.
- Indexed chunks loaded: d17299b0-44a2-432f-85cb-806d0c2bdb96: 49.
- Project architecture verified from source: FastAPI chat route calls `services.chat_service.generate_answer`; query and document embeddings use Amazon Bedrock Titan Text Embeddings v1; embeddings and redacted chunks are stored in Amazon S3; MongoDB stores document ownership and conversations; retrieval is in-process cosine similarity over cached S3 chunk vectors, top K=5; there is no reranker in the production path; generation uses the configured Amazon Bedrock Chat model.
- This runner invokes the same backend `generate_answer` service with authorized live document IDs, instruments the actual embedding/retrieval/generation calls, and does not mock the RAG model or retrieval. It does not include HTTP middleware, conversation persistence, browser, or network round-trip overhead in per-question latency.
- The test set is grounded in one live accessible secondary literature-survey PDF. There are not enough accessible documents to validate actual cross-document retrieval; two cross-document cases are still run against the available corpus and their correct target is to acknowledge the unavailable primary-source documents.

## Methodology

- Retrieval K: 5. For answerable questions, expected evidence passages are matched against the indexed source chunks before execution; P@K uses exact annotated evidence-chunk IDs divided by K, and Recall@K uses retrieved annotated evidence-chunk IDs divided by all annotated evidence-chunk IDs for that question. This is a closed, passage-level gold set, not a claim that every semantically relevant chunk in the corpus was exhaustively labeled. Unanswerable and cross-document-unavailable questions have no complete relevant-chunk gold set and are excluded from both metrics.
- Expected answers and verbatim support passages are recorded in `test_dataset.csv`; the runner verifies each answerable support passage against the live indexed chunk cache. Invalid/missing annotations are excluded from retrieval metrics and noted.
- Answer correctness is an automated LLM-judge score (0-5), not a manual score. Judge model: `amazon.nova-lite-v1:0`; it is the same configured Bedrock model used for generation, with no provider/model substitution. The fixed prompt is in `run_evaluation.py`. Self-judging may introduce bias; the claim/evidence output is retained for independent review. No independent human review was performed for this run.
- Faithfulness is supported factual claims divided by judged verifiable factual claims. A claim is counted as supported only if the judge marks it supported and its cited evidence quote is found verbatim (after whitespace/punctuation normalization) in the retrieved passages. No claims yields N/A. The judge is not an independent human verifier.
- Latency is wall-clock duration around the backend question-to-answer `generate_answer` call, including embedding, S3-backed retrieval (including cold cache load for the first question), and generation, excluding the additional judge call and API/HTTP/conversation persistence overhead. Embedding, retrieval, and generation phase times are also recorded when those phases complete.
- P95 is reported only when at least 20 RAG executions succeed (nearest-rank definition). Missing scores are excluded, with denominators stated below.

## Aggregate Results

- RAG execution status counts: `{"success": 33}`.
- Correctness: average 4.364/5 over 33 judged answers; 0 successful answers lacked a judge score. Score distribution (n=33): `{"0": 2, "1": 1, "2": 1, "3": 0, "4": 4, "5": 25}`.
- Faithfulness (aggregate supported claims / total claims): 0.477 (51/107 claims). Mean per-answer score: 0.558 over 31 answers with at least one factual claim; N/A for 2 successful answers.
- Precision@5: 0.160 (24/150; 30 questions with validated evidence).
- Recall@5: 0.558 (24/43 annotated evidence chunks; same 30 questions).
- End-to-end latency: mean 4.805 s and median 4.129 s over 33 successful executions; P95 9.261 s (33 successful samples; minimum 20 required). Failed requests are reported separately and excluded from latency aggregates.
- Unanswerable/cross-document cases: 3 questions; correct refusals 2/3 judge-assessed cases (0.667). Unassessed refusals: 0.
- Failure rate: 0/33 RAG requests (0.000); judge failures after successful RAG requests: 0.
- Low correctness scores (0-2/5; quality failures, not request failures): 4/33; categories `{"ambiguous": 1, "cross_document_unavailable": 1, "multi_evidence": 2}`; question IDs: Q015, Q028, Q030, Q033.
- Dataset categories: `{"ambiguous": 2, "condition_exception": 3, "cross_document_unavailable": 2, "direct_factual": 9, "multi_evidence": 16, "unanswerable": 1}`.

## Per-Question Failures and Caveats

- No failed RAG requests or judge failures were recorded.

This report describes only the single accessible PDF and the exact live backend configuration at run time. It does not establish cross-document retrieval quality or generalize to other documents, domains, users, or query distributions.
