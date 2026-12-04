# Live RAG evaluation

This evaluation uses the existing FastAPI backend's `services.chat_service.generate_answer` function. It does not mock the embedding model, S3 chunks, vector retrieval, or answer generation, and does not add a normal API endpoint. The runner instruments the service call only within its evaluation process to capture the real retrieved passages and phase durations.

## Verified implementation

- API: FastAPI `POST /chat` in `admin/app.py`; the route validates document ownership and calls `generate_answer`.
- Ingestion: `admin/services/document_service.py` extracts PDF pages, splits them into 1,000-character chunks with 200-character overlap, redacts chunk text, obtains embeddings, then stores PDFs and JSON chunk/embedding records in S3. MongoDB stores document ownership/filename and conversation data.
- Embeddings: Amazon Bedrock `amazon.titan-embed-text-v1` in `admin/services/embedding_service.py` and `chat_service.py`.
- Retrieval: `admin/services/retrieval_service.py` loads allowed document vectors from S3, caches them in process, and ranks by cosine similarity. The immutable baseline used top 5; after the controlled K sweep and K-only answer test, the current `/chat` route requests top 8. The production path has no reranker.
- Generation: the Bedrock `ChatBedrockConverse` model selected by `CHAT_MODEL_ID` (default `amazon.nova-lite-v1:0`) in `admin/services/chat_service.py`, with a document-grounded system/user prompt.
- Frontend: Angular `ApiService` calls the FastAPI endpoints with credentialed HTTP requests. A separate Streamlit interface calls the same backend through `User/services/api_service.py`.
- Data-source limitations: MongoDB and S3 are live dependencies, not a Bedrock Knowledge Base. The inspected authenticated `/documents` endpoint exposed one PDF at evaluation authoring time. The source report, not the proposed Expert Copilot architecture described inside that report, is what is evaluated.

## Dataset and scoring

`test_dataset.csv` contains 33 fixed questions. The expected answers and quoted evidence were authored from the live indexed PDF passages. Before sending any question to a model, the runner checks every answerable evidence quote against the live indexed chunks; it stops without running if those labels do not match. The two `cross_document_unavailable` cases are deliberately marked unanswerable because only one secondary survey document is accessible and the original papers are not in the live corpus. Another unanswerable question asks for information absent from the survey.

The saved baseline uses K=5. For answerable cases, a gold relevant chunk is one containing an annotated verbatim supporting passage. Baseline Precision@5 is the fraction of the five returned chunks with those annotated IDs; Recall@5 is the fraction of all annotated gold-evidence chunk IDs retrieved. These are closed, passage-level labels and do not claim exhaustive semantic relevance labels for every corpus chunk. No retrieval precision/recall is computed for unanswerable or unavailable cross-document cases. The improvement report records the K=3/5/8 sweep and current K=8 choice; its experimental CSVs must be used for those comparisons.

Correctness is an **automated** 0–5 LLM-judge score, not a human-verified score. The judge is the same configured Bedrock model used for generation, with no provider or model substitution. The fixed judge instructions are in `run_evaluation.py`; its score and rationale are saved per answer. A judge model can favor its own generated answer, so independently review scores before using them as research claims. No independent human review was performed for the recorded run.

Faithfulness is supported factual claims divided by all verifiable factual claims identified by the judge. A claim only counts as supported if the judge marks it supported and the accompanying evidence quote matches retrieved context; zero claims is N/A. This is still an automated measure. Latency is the wall-clock duration of `generate_answer`, including actual query embedding, retrieval (including S3 cache loading on the first question), and generation. It excludes judge calls, FastAPI/HTTP, conversation persistence, and browser/network time. Embedding, retrieval, and model invocation durations are also saved. P95 is included only with at least 20 successful RAG executions.

The runner also asks the same configured judge for context relevance, answer
relevance, and answer completeness (0–5). Context Precision is ranked average
precision at K over exact annotated evidence chunks; Context Recall and
Retrieval Recall@K are retrieved annotated chunks divided by all annotated gold
chunks. Retrieval Precision@K divides annotated hits by configured K.
Hallucination detection is reported as the **share of judge-identified factual
claims lacking quote-verified support**, a risk proxy rather than proof that a
claim is false. Judge scores are automated and use the generation model, not an
independent reviewer.

`report_generator.py` exports `evaluation_results.csv`,
`evaluation_details.json`, `evaluation_summary.txt`, `evaluation_report.pdf`,
and `evaluation_metrics.svg` from a recorded `detailed_results.json`.
Historical records without the added judge metrics or batch wall time are
explicitly reported as not measured. The local exporter makes no AWS calls.

## Run again

Requirements: Docker Compose services `admin` and MongoDB are running and healthy; the configured S3 bucket, AWS credentials/permissions, and Bedrock model access are available. Use document IDs returned by the authenticated `/documents` endpoint. Do not copy credentials into commands or reports.

From the repository root in PowerShell:

```powershell
$runDir = "evaluation\run-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $runDir | Out-Null
docker compose cp evaluation/run_evaluation.py admin:/tmp/run_evaluation.py
docker compose cp evaluation/test_dataset.csv admin:/tmp/test_dataset.csv
docker compose exec -T -w /app admin env PYTHONPATH=/app python /tmp/run_evaluation.py --dataset /tmp/test_dataset.csv --document-id <ACCESSIBLE_DOCUMENT_ID> --top-k 8 --output-dir /tmp/rag-evaluation
docker compose cp admin:/tmp/rag-evaluation/result_recording.csv "$runDir\result_recording.csv"
docker compose cp admin:/tmp/rag-evaluation/detailed_results.json "$runDir\detailed_results.json"
docker compose cp admin:/tmp/rag-evaluation/evaluation_summary.md "$runDir\evaluation_summary.md"
python evaluation/report_generator.py --details "$runDir\detailed_results.json" --output-dir "$runDir"
```

The command uses K=8 to match the current `/chat` route; use `--top-k 5` to reproduce the saved baseline configuration. Repeat `--document-id <ID>` for each document that is actually accessible. The runner checks that selected documents exist in MongoDB and share a valid owner/organization, then applies the project's document-ownership check. It creates a new evaluation run ID unless `--run-id` is specified. Outputs go into a new timestamped directory so the saved baseline files are not overwritten. The generated CSV, JSON, and summary report contain actual results for that run; failed requests are retained with an error note, and scores are left N/A rather than invented.

The live run makes paid query-embedding, generation, and judge calls. Obtain
approval before running the full dataset or otherwise starting a large
evaluation.

The current report is specific to the recorded run and available document set. Upload/authorize more source documents and create new source-verified questions before drawing conclusions about cross-document RAG behavior.

## Controlled improvement experiments

`improvement_audit.md` records the verified baseline and its limitations. To run the K=3/5/8 retrieval sweep and the K=5 prompt-only comparison without overwriting the original evaluation artifacts, first copy the fixed dataset, immutable baseline JSON, and both runner files into the running admin container:

```powershell
docker compose cp evaluation/test_dataset.csv admin:/tmp/test_dataset.csv
docker compose cp evaluation/detailed_results.json admin:/tmp/baseline_detailed_results.json
docker compose cp evaluation/run_evaluation.py admin:/tmp/run_evaluation.py
docker compose cp evaluation/run_improvement_experiments.py admin:/tmp/run_improvement_experiments.py
docker compose exec -T -w /app admin env PYTHONPATH=/app:/tmp python /tmp/run_improvement_experiments.py --dataset /tmp/test_dataset.csv --baseline-results /tmp/baseline_detailed_results.json --document-id d17299b0-44a2-432f-85cb-806d0c2bdb96 --output-dir /tmp/rag-improvements
docker compose cp admin:/tmp/rag-improvements/baseline_vs_improved.csv evaluation/baseline_vs_improved.csv
docker compose cp admin:/tmp/rag-improvements/failure_analysis.csv evaluation/failure_analysis.csv
docker compose cp admin:/tmp/rag-improvements/manual_review.csv evaluation/manual_review.csv
docker compose cp admin:/tmp/rag-improvements/improvement_report.md evaluation/improvement_report.md
docker compose cp admin:/tmp/rag-improvements/detailed_results.json evaluation/improvement_experiment_results.json
```

The runner checks that the supplied baseline JSON was created from the exact dataset, verifies document ownership and evidence passages against the live S3 chunks, and writes new artifacts only. It first measures K=3/5/8 retrieval using one actual query embedding per question. It then runs the existing and evidence-focused prompts at K=5, plus the existing prompt at K=8, through the configured live service and judge. This permits separate prompt-only and K-only answer comparisons. The original `detailed_results.json`, `result_recording.csv`, and `evaluation_summary.md` are not overwritten.

To measure the combined K=8 and evidence-focused prompt configuration without rerunning the completed cells, copy and execute the supplementary runner:

```powershell
docker compose cp evaluation/run_evidence_k8_experiment.py admin:/tmp/run_evidence_k8_experiment.py
docker compose cp evaluation/run_improvement_experiments.py admin:/tmp/run_improvement_experiments.py
docker compose exec -T -w /app admin env PYTHONPATH=/app:/tmp python /tmp/run_evidence_k8_experiment.py --dataset /tmp/test_dataset.csv --baseline-results /tmp/baseline_detailed_results.json --existing-experiment-results /tmp/rag-improvements/detailed_results.json --document-id d17299b0-44a2-432f-85cb-806d0c2bdb96 --output-dir /tmp/rag-improvements
docker compose cp admin:/tmp/rag-improvements/evidence_focused_k8_results.json evaluation/evidence_focused_k8_results.json
docker compose cp admin:/tmp/rag-improvements/evidence_focused_k8_summary.csv evaluation/evidence_focused_k8_summary.csv
python evaluation/merge_evidence_k8_results.py --evaluation-dir evaluation
```

The merge step adds the supplementary K=8 cell to `baseline_vs_improved.csv`, `failure_analysis.csv`, `manual_review.csv`, `improvement_report.md`, and `improvement_experiment_results.json`. It changes only experiment outputs; the original baseline files remain unchanged.

The K sweep is retrieval-only. The prompt comparison uses the same model for generation and judging, so answer and faithfulness scores remain automated and potentially biased. `manual_review.csv` contains actual outputs and evidence for selected cases; human-assessment fields remain blank with status `pending_human_review` until an independent human completes them. Quote-verified faithfulness is not equivalent to a claim being disproven when its quote check fails, and closed exact-passage precision/recall are not exhaustive semantic relevance metrics.
