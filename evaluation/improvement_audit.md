# RAG Improvement Audit

## Scope and baseline integrity

This audit uses the saved live evaluation, not a reconstructed run:

- Run ID: `6c82ee56daad4f93839497e9191300fc`
- Fixed dataset: 33 questions; SHA-256 `afd3c254949e0f6e105f54b839bb25ecb65910e9d1a7f23a5d785015878c0df8`
- Immutable baseline artifact hashes:
  - `result_recording.csv`: `2baed5cc803b688ca7961e9903bedd1b9572395a6e32335b025efaf1aea2d0ac`
  - `detailed_results.json`: `f9be465268b96449dc320f34a9d35ad74005dedcee2fc9f8d6853d7cedcbe25e`
  - `evaluation_summary.md`: `e9b1825a9cacb04ddbac09e4624e7b7b91f2c6be2be04a4fac5684b5a7408725`

The 33 JSON executions and CSV rows agree on the run/question IDs, scores, and latency values. Recomputed baseline metrics match the saved summary: 33/33 successful requests; automated answer score mean 4.364/5; reported claim-level faithfulness 51/107 (47.7%); closed-set Precision@5 24/150 (16.0%) and Recall@5 24/43 (55.8%); mean latency 4.805 s, median 4.129 s, nearest-rank P95 9.261 s. The maximum request latency is 22.892 s; the first request includes cold S3/cache load and is not representative of warm retrieval.

## Verified architecture and runtime path

The live `/chat` route in `admin/app.py` validates the requested document IDs against the authenticated user's and organization's MongoDB ownership records before invoking `services.chat_service.generate_answer`. The RAG service embeds the question with Bedrock Titan Text Embeddings v1, calls the in-process `services.retrieval_service.retrieve_documents`, builds a context, and generates with the configured `ChatBedrockConverse` model. The indexed chunk JSON (text, metadata, document ID, chunk ID, and embedding) is read from S3 and cached in process. MongoDB stores document ownership/filenames and conversation history. This runtime does **not** call Amazon Bedrock Knowledge Bases; no reranker is in the production request path.

The captured baseline uses top K=5, one accessible PDF, and 49 indexed chunks. Live inspection of that PDF's cached S3 vectors found 49 unique chunk IDs, 1,536 dimensions for every vector, no zero vectors, and vector norms from 9.323 to 16.340. Ingestion uses `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)`. Retrieval normalizes the query and indexed vectors before dot-product cosine ranking, maps each selected vector back to its stored chunk metadata/IDs, and sorts the selected results by descending score. The API's document ownership filter is applied before retrieval; the retrieval service itself trusts its caller's document IDs. The evaluation runner independently checked document ownership.

No embedding-dimension or vector/chunk mapping defect was found in the live 49-chunk index. The static loader does not reject inconsistent dimensions or malformed metadata explicitly; malformed S3 records are skipped with a warning and a dimension mismatch can fail matrix construction. This is a robustness concern, not an observed cause of this run's quality results. Tied-score ordering could depend on `argpartition`, but the observed evaluation does not establish ties as a quality cause.

## Baseline failures and evidence

The four lowest answer correctness scores (0–2/5) are Q015, Q028, Q030, and Q033:

| Question | Baseline score | Evidence-based finding |
|---|---:|---|
| Q015 | 0/5 | The answer refused. Top-5 included a comparative-table chunk mentioning multimodal cross-modal alignment, attention fusion, and GNN/KG, but not the full list of modalities. The directly supporting chunk was not among the returned five. This combines retrieval incompleteness with an appropriately cautious answer to incomplete context. |
| Q028 | 2/5 | The answer said the report did not explicitly list application areas, then speculated. The retrieved five did not include the report's explicit application list; the relevant chunk is present in the corpus and is retrieved for other questions. This is principally a retrieval miss, followed by a generation failure to stop rather than speculate. |
| Q030 | 0/5 | The question requires the two original papers' full evaluation protocols, but only a secondary survey is available. The answer claimed the results were not directly comparable without establishing that from the retrieved evidence. This is a cross-document/source-availability limitation and an overclaim, not evidence that the full papers were indexed. |
| Q033 | 1/5 | “Which result was better?” is underspecified; the expected interpretation is a particular comparison in the source. Retrieval returned unrelated chunks and the answer assumed a comparison. This is an ambiguous-query/retrieval failure. |

Other notable cases:

- Q002 scored 4/5 with no annotated evidence chunk in the top five. Yet retrieved chunk `68441f99-...` explicitly says that Table I summarizes ten works and divides them into organizational, AI-native, and foundational/technical-grounding clusters. The dataset's two quoted gold passages map to different chunk IDs that were not retrieved. The closed-set metric therefore records zero for evidence that is substantively present in a retrieved, unannotated chunk.
- Q015's retrieved `8233206f-...` comparative-table chunk is relevant to the fusion techniques, but does not contain the complete modalities requested. It must not be counted as fully sufficient gold evidence without a revised relevance rubric.
- Q032 correctly refused the unsupported motor-specification request, but its answer then included generic explanatory material. The judge rated the refusal correct; its claim-based faithfulness score was 0. This shows that refusal correctness and groundedness are distinct.
- Q029 is a correct refusal because the full original Alatawi and Cui Kai papers are absent. Q030 is the incorrect refusal-rate case: it answered with unsupported reconciliation rather than stating the source-level limitation. The baseline correct-refusal rate is 2/3.

## Measurement and annotation limitations

1. **Precision@5 is not corpus-wide semantic precision.** The runner labels a chunk relevant only when it contains one of the dataset's quoted evidence strings. It does not exhaustively mark every chunk that can support an answer. Q002 is a concrete false-negative in the labels. Thus 16.0% is valid only as *precision against this closed exact-passage gold set* and likely understates semantic relevance for at least some queries. Do not interpret it as a reliable estimate of general retrieval precision.
2. **Recall@5 has the same incomplete-gold limitation.** The 55.8% figure measures retrieval of exact-passage-matched chunk IDs, not all sufficient evidence. Supporting passages are mapped to chunk IDs from the live indexed chunks, and the runner records missing passages; however, a quoted passage's presence does not prove that the annotations enumerate all relevant chunks.
3. **Faithfulness is conservative and automated.** The saved 107 claim assessments contain 96 claims the same configured model judge marked supported, but only 51 evidence quotes passed the runner's verbatim-after-normalization check. The reported 47.7% is the latter's strict quote-verification rate, not a human-verified hallucination rate. The baseline JSON retains the accepted quote or an empty string, not the judge's rejected raw quote, so rejected-quote adjudication cannot be reconstructed from this artifact. The generation model and judge are both `amazon.nova-lite-v1:0`, creating self-evaluation bias.
4. **No independent human review exists for this run.** The baseline contains no independently assessed answer sample. Q015/Q028/Q030/Q033 and Q002/Q032 are high-value cases for manual review, but must not be reported as human-scored.
5. **Latency scope is narrower than a user request.** The saved timing measures the service call, including query embedding, retrieval, and generation, but excludes HTTP, conversation persistence, and the judge. The run has only one cold first-request sample; it does not provide separately controlled cold-versus-warm distributions. The source timings show generation dominates warm latency and cached retrieval is negligible, so retrieval-time micro-optimization is not justified by this run.
6. **Single-document scope.** One secondary survey PDF and 49 chunks cannot validate true cross-document retrieval. The cross-document-unavailable tests assess source limitations, not cross-document retrieval performance.

## Root causes and recommended sequence

1. Preserve the files and hashes above as the immutable baseline.
2. First run a retrieval-only K sweep (K=3, 5, 8) on the same 33 questions, same S3 vectors, and same Bedrock query embeddings. Reuse each question embedding across K values. Report exact-annotation metrics as closed-set lower-bound measurements and separately inspect the changed evidence for known misses. Do not change chunking, embeddings, and ranking together.
3. Evaluate a shorter, evidence-focused generation prompt at the existing K=5. It should answer the asked question first, state when available context is insufficient, avoid unsupported elaboration, and cite only returned chunk IDs. Keep model and all other settings fixed. Compare actual generated answers and judge results, while clearly retaining the same-model judge caveat.
4. Repair evaluation instrumentation in new experiment artifacts only: retain raw judge evidence quotes and distinguish judge-marked support from quote-validated support. Add manually adjudicated relevance labels before treating precision/recall as semantic metrics. Use `N/A` when evidence completeness or independent review is unavailable.
5. Do not change chunking or add a reranker unless controlled results identify a remaining issue. Current evidence identifies missed relevant chunks and a prompt that encourages unnecessary detail, but does not yet show a latency bottleneck in local vector retrieval.

No production retrieval or generation change is justified by this audit alone. Experiments should be run against the fixed dataset and the preserved baseline before selecting a production default. Any remaining need for primary-source documents or human review must be reported as a blocker, not filled with inferred data.
