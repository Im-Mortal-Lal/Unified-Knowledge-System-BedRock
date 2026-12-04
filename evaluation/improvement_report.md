# RAG Improvement Experiment Report

- Experiment run ID: `0f5aa9b2499647b5b451ef30072d4b8b`
- Fixed dataset SHA-256: `afd3c254949e0f6e105f54b839bb25ecb65910e9d1a7f23a5d785015878c0df8`
- Accessible live documents: d17299b0-44a2-432f-85cb-806d0c2bdb96
- Indexed chunks: d17299b0-44a2-432f-85cb-806d0c2bdb96: 49
- Live vector dimensions: [1536]; zero vectors: 0; duplicate chunk IDs: 0.
- Cold S3 index/cache load measured separately: 13.026 s; controlled generation runs start with the index warm.
- Provider configuration: Bedrock embedding `amazon.titan-embed-text-v1`; generation/judge `amazon.nova-lite-v1:0` in `us-east-1`.

## Controlled experiments

1. **Retrieval-only K sweep:** K=3, 5, and 8, same fixed question set, unchanged 49 S3 vectors, Bedrock query embeddings, and current cosine ranking. One query embedding per question is reused across K values. No answers are generated in this sweep.
2. **Prompt-only A/B:** Existing prompt versus evidence-focused prompt, both at K=5. Each variant executes the actual configured embedding, retrieval, and generation service on the same questions. Model, temperature, corpus, and retrieval method remain unchanged. The judge is the same configured model as generation.
3. **K-only generation check:** The existing prompt is also run at K=8. Comparing it with the existing-prompt K=5 rerun changes only K.
4. **Baseline reference:** The saved 33-question run is included as historical context. Since model output is stochastic and the run occurred at a different time, only the same-run comparisons are controlled generation comparisons.

## Results

| Configuration | Successful | Answer mean /5 (n) | Faithfulness (supported/claims) | Precision@K | Recall@K | Correct refusal | Mean / median / P95 latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| saved_live_baseline | 33/33 | 4.364 (n=33) | 0.477 (51/107) | 0.160 (24/150) | 0.558 (24/43) | 2/3 | 4.805 / 4.129 / 9.261 |
| existing_prompt_k5_rerun | 33/33 | 4.303 (n=33) | 0.451 (46/102) | 0.160 (24/150) | 0.558 (24/43) | 2/3 | 4.497 / 4.350 / 6.490 |
| evidence_focused_prompt_k5 | 33/33 | 4.030 (n=33) | 0.688 (53/77) | 0.160 (24/150) | 0.558 (24/43) | 2/3 | 1.174 / 1.146 / 1.678 |
| existing_prompt_k8 | 33/33 | 4.455 (n=33) | 0.583 (56/96) | 0.113 (27/240) | 0.628 (27/43) | 3/3 | 4.660 / 4.599 / 7.264 |
| evidence_focused_prompt_k8 | 33/33 | 4.152 (n=33) | 0.653 (49/75) | 0.113 (27/240) | 0.628 (27/43) | 2/3 | 1.213 / 1.123 / 2.222 |
| retrieval_k3 | 33/33 | N/A | N/A | 0.244 (22/90) | 0.512 (22/43) | N/A | N/A / N/A / N/A |
| retrieval_k5 | 33/33 | N/A | N/A | 0.160 (24/150) | 0.558 (24/43) | N/A | N/A / N/A / N/A |
| retrieval_k8 | 33/33 | N/A | N/A | 0.113 (27/240) | 0.628 (27/43) | N/A | N/A / N/A / N/A |

### Production decision

The existing-prompt K=8 run is the selected production retrieval setting and is now used by the `/chat` route. Against the controlled existing-prompt K=5 rerun on the same 33 questions, K=8 improved automated correctness from 4.303 to 4.455/5, quote-verified faithfulness from 46/102 (0.451) to 56/96 (0.583), closed-set evidence recall from 24/43 (0.558) to 27/43 (0.628), and correct refusal from 2/3 to 3/3. Mean request latency increased by 0.163 seconds (4.497 to 4.660 seconds); closed-set precision decreased from 0.160 to 0.113 because the denominator includes more retrieved passages. These are controlled same-dataset, same-run results, but correctness and faithfulness remain same-model automated measures, with incomplete exact-passage labels and no independent human review. The evidence-focused prompt remains experimental and is not used by the production route.

### Citation reference validation

- evidence_focused_prompt_k5: 76 source-label citations across 33 labeled-source answers; 0 labels did not map to a returned source.
- evidence_focused_prompt_k8: 91 source-label citations across 33 labeled-source answers; 0 labels did not map to a returned source.

### Metric denominators and interpretation

- Correctness is the same-model automated judge's 0–5 score; denominator is the number of successful answers with a judge score. Score distributions and denominators are in `baseline_vs_improved.csv`.
- Faithfulness is supported claims divided by all judge-identified factual claims, where a claim counts as supported only if the judge marked it supported **and** its evidence quote is found in retrieved text after word normalization. Raw judge quotes and quote-validation outcomes are retained in `detailed_results.json`. This is not independent human verification.
- The evidence-focused prompt uses short source labels mapped to the returned chunk IDs. Citation counts and invalid source-label counts are recorded in `baseline_vs_improved.csv`; zero invalid markers does not independently prove that every cited passage entails its sentence.
- Precision@K uses the number of retrieved IDs matching exact annotated support-passage chunks divided by the number of returned chunks for questions with validated, answerable gold evidence. Recall@K divides the same hits by the number of exact-passage-matched gold chunk IDs. The annotations are not exhaustive semantic relevance labels; Q002 shows a retrieved passage that is substantively relevant but is absent from its gold-ID set. Therefore these values are closed-set measurements and may understate semantic relevance.
- Unanswerable and cross-document-unavailable questions are excluded from retrieval precision/recall. Correct refusal is correct refusals divided by cases with an automated refusal judgement.
- Request latency is measured around actual service calls and includes query embedding, S3-backed retrieval, and generation; it excludes judging, HTTP, and conversation persistence. Controlled prompt latencies start with a warm S3 cache. P95 is reported only with at least 20 samples using nearest rank. Cold index load is reported separately.

## Failure attribution

See `failure_analysis.csv` for per-question labels and evidence IDs. A zero hit against incomplete exact-passage labels is not called a proven retrieval failure. Unsupported statements are not labeled hallucinations without checking retrieved context. Primary-paper requests remain source limitations because only a secondary survey PDF is indexed.

The additional evidence-focused K=8 cell scored 4.152/5 (33 answers), with quote-verified faithfulness 49/75 and correct refusal 2/3. It produced zero invalid source labels, but the score and refusal results do not support promoting it over the existing-prompt K=8 configuration without human review.

## Human review and limitations

The generation and automated judge use the same Bedrock model (`amazon.nova-lite-v1:0`), so judge scores may be biased toward generated answers. `manual_review.csv` contains actual answers and evidence for six representative questions, with human-assessment fields deliberately left empty and marked pending. No human scores are claimed. Complete independent assessment requires a human reviewer.

Only one secondary PDF (49 chunks) was accessible. Cross-document retrieval, generalization to other documents, exhaustive semantic precision/recall, and true cold-versus-warm user-facing latency distributions cannot be established from this experiment.

## Reproduction

Use the exact command in `README.md`; it runs this script in the existing admin container with the live configured AWS credentials and model. No provider, embedding model, index, or normal user-facing endpoint is substituted.
