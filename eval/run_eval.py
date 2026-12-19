"""Run the 100-question retrieval evaluation and write honest JSON results."""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ADMIN = ROOT / "admin"
if str(ADMIN) not in sys.path:
    sys.path.insert(0, str(ADMIN))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("EMBEDDING_BACKEND", "local")
os.environ.setdefault("LLM_BACKEND", "extractive")
os.environ.setdefault("GRADE_BACKEND", "lexical")
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("MONGO_BACKEND", "memory")
os.environ.setdefault("RETRIEVAL_MODE", "hybrid")
os.environ.setdefault("FAISS_INDEX_DIR", str(ROOT / "data" / "eval_faiss"))
os.environ.setdefault("LOCAL_STORAGE_DIR", str(ROOT / "data" / "eval_storage"))

from eval.build_corpus import QA_PATH, SAMPLE_DIR, main as build_corpus  # noqa: E402
from services.embedding_service import embed_query  # noqa: E402
from services.faiss_store import persist_document_index  # noqa: E402
from services.hybrid_retrieval import rank_chunks  # noqa: E402
from services.pdf_service import process_pdf  # noqa: E402


RESULTS_DIR = ROOT / "results"
UNMEASURED_REASON = "not yet measured; requires LLM API credentials"


def _normalize(text: str) -> str:
    return " ".join((text or "").lower().split())


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if percentile == 50:
        return float(statistics.median(ordered))
    rank = max(1, int(round((percentile / 100) * len(ordered))))
    return float(ordered[min(len(ordered), rank) - 1])


def load_questions() -> list[dict]:
    if not QA_PATH.exists() or not any(SAMPLE_DIR.glob("*.pdf")):
        build_corpus()
    rows = []
    with QA_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if len(rows) != 100:
        raise SystemExit(f"qa_100.jsonl must contain 100 questions, found {len(rows)}")
    return rows


def index_sample_docs() -> list[dict]:
    chunks = []
    for pdf_path in sorted(SAMPLE_DIR.glob("*.pdf")):
        parsed = process_pdf(pdf_path.read_bytes(), filename=pdf_path.name)
        document_id = pdf_path.stem
        document_chunks = []
        from services.embedding_service import generate_embeddings

        embeddings = generate_embeddings(parsed["chunks"])
        for index, (document, embedding) in enumerate(zip(parsed["chunks"], embeddings)):
            chunk = {
                "document_id": document_id,
                "chunk_id": f"{document_id}-{index}",
                "filename": pdf_path.name,
                "text": document.page_content,
                "metadata": document.metadata,
                "embedding": embedding,
            }
            document_chunks.append(chunk)
            chunks.append(chunk)
        persist_document_index(document_id, document_chunks)
    return chunks


def _chunk_text(chunk: dict) -> str:
    metadata = chunk.get("metadata") or {}
    # Score the retrieved child itself. Parent text is attached later for generation
    # and must not make a sibling child count as a hit.
    return " ".join(
        part
        for part in (
            chunk.get("text") or "",
            metadata.get("raw_text") or "",
        )
        if part
    )


def hit_at_k(retrieved: list[dict], snippet: str, k: int) -> bool:
    gold = _normalize(snippet)
    for chunk in retrieved[:k]:
        if gold in _normalize(_chunk_text(chunk)):
            return True
    return False


def reciprocal_rank(retrieved: list[dict], snippet: str) -> float:
    gold = _normalize(snippet)
    for rank, chunk in enumerate(retrieved, start=1):
        if gold in _normalize(_chunk_text(chunk)):
            return 1.0 / rank
    return 0.0


def llm_credentials_available() -> bool:
    if os.getenv("OPENAI_API_KEY") or os.getenv("RAGAS_API_KEY"):
        return True
    try:
        import boto3

        return boto3.Session().get_credentials() is not None
    except Exception:
        return False


def maybe_run_ragas(questions: list[dict], indexed_chunks: list[dict]) -> dict:
    if not llm_credentials_available():
        return {
            "measured": False,
            "reason": UNMEASURED_REASON,
            "metric": "ragas_answer_faithfulness",
        }
    # Credentials exist, but this runner still only scores faithfulness when a
    # generation pass actually produced answers. Retrieval-only eval does not
    # call the chat model, so faithfulness stays unmeasured unless --with-ragas
    # is added later and answers are generated.
    return {
        "measured": False,
        "reason": UNMEASURED_REASON,
        "metric": "ragas_answer_faithfulness",
        "note": "LLM credentials were detected, but this run measured retrieval only.",
    }


def run() -> dict:
    questions = load_questions()
    chunks = index_sample_docs()
    scored = _score_questions(questions, chunks)
    hard = _score_hard_split()
    from services.rerank import resolve_rerank_backend

    ragas = maybe_run_ragas(questions, chunks)
    summary = {
        "measured_at": datetime.now(timezone.utc).isoformat(),
        "question_count": len(questions),
        "chunk_count": len(chunks),
        "embedding_backend": os.getenv("EMBEDDING_BACKEND", "local"),
        "retrieval_mode": os.getenv("RETRIEVAL_MODE", "hybrid"),
        "rerank_backend": resolve_rerank_backend(),
        "recall_at_3": scored["recall_at_3"],
        "recall_at_5": scored["recall_at_5"],
        "hits_at_3": scored["hits_at_3"],
        "hits_at_5": scored["hits_at_5"],
        "mrr": scored["mrr"],
        "retrieval_latency_ms": scored["retrieval_latency_ms"],
        "hard_split": hard,
        "ragas_faithfulness": ragas,
        "end_to_end_llm_latency": {
            "measured": False,
            "reason": UNMEASURED_REASON,
        },
        "questions": scored["questions"],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "retrieval_eval.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    compact = {key: value for key, value in summary.items() if key != "questions"}
    (RESULTS_DIR / "retrieval_eval_summary.json").write_text(
        json.dumps(compact, indent=2), encoding="utf-8"
    )
    print(json.dumps(compact, indent=2))
    return summary


def _score_questions(questions: list[dict], chunks: list[dict]) -> dict:
    per_question = []
    latencies_ms = []
    hits_at_3 = 0
    hits_at_5 = 0
    reciprocal_ranks = []

    for row in questions:
        started = time.perf_counter()
        query_vector = embed_query(row["question"])
        retrieved = rank_chunks(query_vector, chunks, top_k=5, query_text=row["question"])
        elapsed_ms = (time.perf_counter() - started) * 1000
        latencies_ms.append(elapsed_ms)
        # MRR needs the gold rank beyond the timed top-5 window.
        ranked_all = rank_chunks(query_vector, chunks, top_k=len(chunks), query_text=row["question"])
        recall3 = hit_at_k(retrieved, row["evidence_snippet"], 3)
        recall5 = hit_at_k(retrieved, row["evidence_snippet"], 5)
        hits_at_3 += int(recall3)
        hits_at_5 += int(recall5)
        reciprocal_ranks.append(reciprocal_rank(ranked_all, row["evidence_snippet"]))
        per_question.append(
            {
                "id": row["id"],
                "question": row["question"],
                "recall_at_3": recall3,
                "recall_at_5": recall5,
                "reciprocal_rank": reciprocal_ranks[-1],
                "latency_ms": round(elapsed_ms, 3),
                "retrieved": [
                    {
                        "filename": item.get("filename"),
                        "chunk_id": item.get("chunk_id"),
                        "page": (item.get("metadata") or {}).get("page"),
                        "score": item.get("score"),
                    }
                    for item in retrieved[:5]
                ],
            }
        )
    return {
        "recall_at_3": hits_at_3 / len(questions),
        "recall_at_5": hits_at_5 / len(questions),
        "hits_at_3": hits_at_3,
        "hits_at_5": hits_at_5,
        "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4),
        "retrieval_latency_ms": {
            "p50": round(_percentile(latencies_ms, 50), 3),
            "p95": round(_percentile(latencies_ms, 95), 3),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 3),
        },
        "questions": per_question,
    }


def _index_pdfs(paths: list[Path]) -> list[dict]:
    from services.embedding_service import generate_embeddings

    chunks = []
    for pdf_path in paths:
        parsed = process_pdf(pdf_path.read_bytes(), filename=pdf_path.name)
        document_id = pdf_path.stem
        document_chunks = []
        embeddings = generate_embeddings(parsed["chunks"])
        for index, (document, embedding) in enumerate(zip(parsed["chunks"], embeddings)):
            chunk = {
                "document_id": document_id,
                "chunk_id": f"{document_id}-{index}",
                "filename": pdf_path.name,
                "text": document.page_content,
                "metadata": document.metadata,
                "embedding": embedding,
            }
            document_chunks.append(chunk)
            chunks.append(chunk)
        persist_document_index(document_id, document_chunks)
    return chunks


def _score_hard_split() -> dict:
    from eval.build_corpus import SAMPLE_DIR
    from eval.hard_benchmark import HARD_DIR, build_hard_benchmark, load_hard_questions

    if not (HARD_DIR / "policy_table.pdf").exists():
        build_hard_benchmark()
    questions = load_hard_questions()
    # Paraphrase questions still point at the original sample PDFs.
    paths = sorted(SAMPLE_DIR.glob("*.pdf")) + sorted(HARD_DIR.glob("*.pdf"))
    chunks = _index_pdfs(paths)
    scored = _score_questions(questions, chunks)
    return {
        "question_count": len(questions),
        "chunk_count": len(chunks),
        "recall_at_3": scored["recall_at_3"],
        "recall_at_5": scored["recall_at_5"],
        "hits_at_3": scored["hits_at_3"],
        "hits_at_5": scored["hits_at_5"],
        "mrr": scored["mrr"],
        "retrieval_latency_ms": scored["retrieval_latency_ms"],
        "misses_at_5": [row["id"] for row in scored["questions"] if not row["recall_at_5"]],
    }


def main() -> None:
    run()


if __name__ == "__main__":
    main()
