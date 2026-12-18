# Evaluation

There are two evaluation tracks in this repository. They measure different things and should not be mixed.

## Offline 100-question retrieval eval

`python -m eval.run_eval` is the reproducible track.

The sample corpus is five generated PDFs in `eval/sample_docs`. `eval/build_corpus.py` writes those PDFs and `eval/qa_100.jsonl`. Each question has a gold evidence snippet copied from one sentence in the corpus. The runner parses the PDFs with `process_pdf`, chunks with the production splitter settings, embeds with the local hasher, and searches a FAISS index over the resulting chunks.

A question is a hit at k when the gold snippet appears in any of the top-k chunk texts.

Measured on this VM and saved in `results/retrieval_eval_summary.json`:

- Questions: 100
- Indexed chunks: 20
- Embedding backend: local
- Recall@3: 0.90 (90/100)
- Recall@5: 0.95 (95/100)
- Retrieval latency p50: 0.483 ms
- Retrieval latency p95: 0.592 ms
- RAGAS answer faithfulness: not yet measured; requires LLM API credentials
- End-to-end LLM answer latency: not yet measured; requires LLM API credentials

Retrieval latency is the wall-clock time for local query embedding plus FAISS search. It does not include PDF parsing, index build, HTTP, MongoDB, or answer generation.

The five Recall@5 misses in that run were Q010, Q050, Q070, Q094, and Q096. Those questions share fewer distinctive terms with their gold sentences, which is expected for a hashing embedder.

## Earlier live Bedrock evaluation

`evaluation/` still contains the older 33-question live run against one accessible survey PDF, with Bedrock embeddings and generation. That report is historical. Its Recall@5 and latency numbers are not the numbers in the README table above.

## What is not claimed

No RAGAS faithfulness score is reported because no LLM judge was called for the 100-question run. No end-to-end chat latency is reported for the same reason.
