"""Generate sample PDFs and the 100-question JSONL dataset."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from eval.corpus import DOCUMENTS, iter_facts
from eval.questions import QUESTIONS


ROOT = Path(__file__).resolve().parent
SAMPLE_DIR = ROOT / "sample_docs"
QA_PATH = ROOT / "qa_100.jsonl"


def _write_pdf(path: Path, title: str, pages: list[list[str]]) -> None:
    pdf = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    for page_number, sentences in enumerate(pages, start=1):
        pdf.setFont("Times-Bold", 16)
        pdf.drawString(72, height - 72, title)
        pdf.setFont("Times-Roman", 11)
        pdf.drawString(72, height - 92, f"Page {page_number}")
        y = height - 130
        for sentence in sentences:
            pdf.drawString(72, y, sentence)
            y -= 28
        pdf.showPage()
    pdf.save()


def build_questions() -> list[dict]:
    facts = list(iter_facts())
    if len(QUESTIONS) != len(facts):
        raise SystemExit(
            f"Expected {len(facts)} questions, found {len(QUESTIONS)} in eval.questions"
        )
    questions = []
    for index, (fact, question) in enumerate(zip(facts, QUESTIONS), start=1):
        questions.append(
            {
                "id": f"Q{index:03d}",
                "question": question,
                "answer": fact["snippet"],
                "evidence_snippet": fact["snippet"],
                "source_filename": fact["filename"],
                "page": fact["page"],
            }
        )
    return questions


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for document in DOCUMENTS:
        _write_pdf(SAMPLE_DIR / document["filename"], document["title"], document["pages"])
    questions = build_questions()
    if len(questions) != 100:
        raise SystemExit(f"Expected 100 questions, built {len(questions)}")
    with QA_PATH.open("w", encoding="utf-8") as handle:
        for row in questions:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"Wrote {len(DOCUMENTS)} PDFs to {SAMPLE_DIR}")
    print(f"Wrote {len(questions)} questions to {QA_PATH}")


if __name__ == "__main__":
    main()
