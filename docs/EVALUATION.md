# Evaluation

There are two evaluation tracks in this repository. They measure different things and should not be mixed.

## Offline 100-question retrieval eval

`python -m eval.run_eval` is the reproducible track.

The sample corpus is five generated PDFs in `eval/sample_docs`. `eval/build_corpus.py` writes those PDFs and `eval/qa_100.jsonl`. Each question has a gold evidence snippet copied from one sentence in the corpus. The runner parses the PDFs with `process_pdf`, chunks with the production parent-child settings, embeds with the local hasher, and ranks the child chunks with the same hybrid FAISS plus BM25 path used by `retrieve_documents` when `RETRIEVAL_MODE=hybrid`.

A question is a hit at k when the gold snippet appears in any of the top-k retrieved child texts. Parent text is not used for that check, so a sibling child does not count as a hit.

The original 100 questions stay in `eval/qa_100.jsonl`. A separate harder split lives in `eval/qa_hard.jsonl` and `eval/hard_docs`. That split does not change the 100-question score.

### Before this retrieval upgrade

Measured on the previous chunker and in-memory FAISS rebuild, at `2026-12-19T15:53:40.983468+00:00`:

- Questions: 100
- Indexed chunks: 20
- Embedding backend: local
- Retrieval mode: hybrid
- Recall@3: 0.95 (95/100)
- Recall@5: 0.97 (97/100)
- MRR: 0.8929
- Retrieval latency p50: 1.014 ms
- Retrieval latency p95: 1.129 ms

Recall@5 misses in that baseline were Q003 at rank 6, Q010 at rank 7, and Q096 at rank 7. The gold sentences were present in the indexed chunks. Each miss was a ranking miss.

### After this retrieval upgrade

Measured on this VM and saved in `results/retrieval_eval_summary.json` at `2026-12-19T16:01:25.900213+00:00`:

- Questions: 100
- Indexed chunks: 36
- Embedding backend: local
- Retrieval mode: hybrid
- Rerank backend during this retrieval timer: lexical, and rerank is outside the timer
- Recall@3: 0.94 (94/100)
- Recall@5: 0.98 (98/100)
- MRR: 0.9207
- Retrieval latency p50: 1.167 ms
- Retrieval latency p95: 1.243 ms
- RAGAS answer faithfulness: not yet measured; requires LLM API credentials
- End-to-end LLM answer latency: not yet measured; requires LLM API credentials

| Metric | Before | After |
| --- | --- | --- |
| Recall@5 | 0.97 (97/100) | 0.98 (98/100) |
| Recall@3 | 0.95 (95/100) | 0.94 (94/100) |
| MRR | 0.8929 | 0.9207 |
| Retrieval latency p50 | 1.014 ms | 1.167 ms |
| Retrieval latency p95 | 1.129 ms | 1.243 ms |

Retrieval latency is the wall-clock time for local query embedding plus hybrid ranking of the top 5. It does not include PDF parsing, index build, reranking, HTTP, MongoDB, or answer generation. MRR uses a separate full ranking of the indexed chunks and is not part of that timer.

After the upgrade, Recall@5 misses are Q010 at rank 13 and Q096 at rank 11. Q003 moved from rank 6 to rank 5, so it is now a Recall@5 hit and still a Recall@3 miss. Recall@3 also missed Q008, Q030, and Q050 in the after run.

### Why Q003, Q010, and Q096 missed the baseline Recall@5

**Q003.** The question is "Which identifiers and fields are stored on each chunk?" The gold sentence is "Each chunk stores a document_id, chunk_id, filename, page number, and raw text." That sentence was in `rag_pipeline.pdf` page 1, and the gold chunk ranked 6 of 20. The five chunks above it were other passages that reuse the same identifier words. Rank 2 was the citation sentence "Each citation returns document_id, filename, page, chunk_id, score, and a short snippet." Rank 1 was the FAISS indexing page, whose metadata sentence mentions chunk text and embeddings. The query words identifiers, fields, stored, and chunk overlap those neighboring passages, so hybrid ranking placed the gold sentence just outside the top 5.

**Q010.** The question is "Which sensitive values are masked before text is embedded?" The gold sentence is "Privacy redaction masks emails, phone numbers, and credential-like strings before embedding." That sentence was on `rag_pipeline.pdf` page 2, and the gold chunk ranked 7 of 20. The query words sensitive, values, masked, and text do not appear in the gold sentence. The page-2 chunk also contained "Query embeddings are generated..." and "The local hashing embedder...", which is why that page still ranked 7. Chunks about FAISS indexes, the standalone search query, PDF upload checks, and S3 encryption ranked above it. The miss is a vocabulary gap between the question and the gold sentence, not a missing passage.

**Q096.** The question is "Which behaviors does pytest cover for this RAG stack?" The gold sentence is "pytest covers PDF parsing, FAISS ranking, citations, history rewrite, and the LangGraph loop." That sentence was on `evaluation_metrics.pdf` page 4, and the gold chunk ranked 7 of 20. The gold sentence contains pytest, FAISS, citations, and LangGraph. It does not contain behaviors or stack. The top five hits were conversational and pipeline chunks about LangGraph, retrieval, grading, and citations. Those chunks share the system words in the question and outranked the pytest sentence.

### Harder split

The same runner also scores 9 harder questions. Four paraphrase the original gold sentences, two look up values in a generated table PDF, and three ask about facts on non-contiguous pages or a cross-reference to Appendix C.

Measured in the same `2026-12-19T16:01:25.900213+00:00` run:

- Questions: 9
- Indexed chunks: 40
- Recall@3: 0.6667 (6/9)
- Recall@5: 0.6667 (6/9)
- MRR: 0.6389
- Retrieval latency p50: 1.393 ms
- Retrieval latency p95: 5.113 ms
- Recall@5 misses: H002, H003, H006

H002 and H003 are paraphrases of the Q010 and Q096 gold sentences. H006 asks "What retention window applies to executives?" The table row `Executive | 90 | days` is present in `policy_table.pdf`, and that chunk ranked outside the top 5. The query word retention also matches the distant-page sentence about a retention exception.

## Earlier live Bedrock evaluation

`evaluation/` still contains the older 33-question live run against one accessible survey PDF, with Bedrock embeddings and generation. That report is historical. Its Recall@5 and latency numbers are not the numbers in the README table above.

## What is not claimed

No RAGAS faithfulness score is reported because no LLM judge was called for the 100-question run. No end-to-end chat latency is reported for the same reason.
