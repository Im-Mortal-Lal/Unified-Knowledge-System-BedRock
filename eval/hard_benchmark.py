"""Harder retrieval cases kept separate from the original 100-question set."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet


ROOT = Path(__file__).resolve().parent
HARD_DIR = ROOT / "hard_docs"
HARD_QA_PATH = ROOT / "qa_hard.jsonl"


PARAPHRASE_QUESTIONS = [
    {
        "id": "H001",
        "question": "What fields does a stored chunk keep for later citation?",
        "evidence_snippet": "Each chunk stores a document_id, chunk_id, filename, page number, and raw text.",
        "source_filename": "rag_pipeline.pdf",
        "page": 1,
        "category": "paraphrase",
    },
    {
        "id": "H002",
        "question": "Which private details are hidden before a passage is turned into a vector?",
        "evidence_snippet": "Privacy redaction masks emails, phone numbers, and credential-like strings before embedding.",
        "source_filename": "rag_pipeline.pdf",
        "page": 2,
        "category": "paraphrase",
    },
    {
        "id": "H003",
        "question": "What automated checks exercise this question-answering stack?",
        "evidence_snippet": "pytest covers PDF parsing, FAISS ranking, citations, history rewrite, and the LangGraph loop.",
        "source_filename": "evaluation_metrics.pdf",
        "page": 4,
        "category": "paraphrase",
    },
    {
        "id": "H004",
        "question": "How does the vector store compare two normalized embeddings?",
        "evidence_snippet": "FAISS IndexFlatIP ranks L2-normalized vectors so inner product equals cosine similarity.",
        "source_filename": "rag_pipeline.pdf",
        "page": 2,
        "category": "paraphrase",
    },
]


TABLE_QUESTIONS = [
    {
        "id": "H005",
        "question": "What is the contractor notice period in days?",
        "evidence_snippet": "Contractor | 14 | days",
        "source_filename": "policy_table.pdf",
        "page": 1,
        "category": "table",
    },
    {
        "id": "H006",
        "question": "What retention window applies to executives?",
        "evidence_snippet": "Executive | 90 | days",
        "source_filename": "policy_table.pdf",
        "page": 1,
        "category": "table",
    },
]


MULTIPAGE_QUESTIONS = [
    {
        "id": "H007",
        "question": "What is the executive severance multiple?",
        "evidence_snippet": "The executive severance multiple is 2.5.",
        "source_filename": "distant_pages.pdf",
        "page": 3,
        "category": "multipage",
    },
    {
        "id": "H008",
        "question": "Where is the retention exception listed?",
        "evidence_snippet": "The retention exception is listed in Appendix C.",
        "source_filename": "distant_pages.pdf",
        "page": 1,
        "category": "cross_reference",
    },
    {
        "id": "H009",
        "question": "How many days do contractors remain covered after notice?",
        "evidence_snippet": "Contractors remain covered for 17 days after notice.",
        "source_filename": "distant_pages.pdf",
        "page": 3,
        "category": "cross_reference",
    },
]


def _write_table_pdf(path: Path) -> None:
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    table = Table(
        [
            ["Role", "Notice", "Unit"],
            ["Contractor", "14", "days"],
            ["Executive", "90", "days"],
            ["Employee", "30", "days"],
        ]
    )
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]
        )
    )
    doc.build(
        [
            Paragraph("Retention Schedule", styles["Title"]),
            Spacer(1, 12),
            Paragraph("The notice table below is the source of record.", styles["Normal"]),
            Spacer(1, 12),
            table,
        ]
    )


def _write_distant_pdf(path: Path) -> None:
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    pages = [
        [
            "Distant Policy Handbook",
            "Page 1",
            "The retention exception is listed in Appendix C.",
            "See Appendix C for the contractor coverage window.",
        ],
        [
            "Distant Policy Handbook",
            "Page 2",
            "Cafeteria hours and visitor badges are handled by reception.",
            "Parking permits are issued on the first Monday of each month.",
        ],
        [
            "Distant Policy Handbook",
            "Page 3",
            "APPENDIX C",
            "Contractors remain covered for 17 days after notice.",
            "The executive severance multiple is 2.5.",
        ],
    ]
    for lines in pages:
        pdf.setFont("Times-Bold", 16)
        pdf.drawString(72, height - 72, lines[0])
        pdf.setFont("Times-Roman", 11)
        y = height - 110
        for line in lines[1:]:
            pdf.drawString(72, y, line)
            y -= 24
        pdf.showPage()
    pdf.save()


def build_hard_benchmark() -> list[dict]:
    HARD_DIR.mkdir(parents=True, exist_ok=True)
    _write_table_pdf(HARD_DIR / "policy_table.pdf")
    _write_distant_pdf(HARD_DIR / "distant_pages.pdf")
    rows = [*PARAPHRASE_QUESTIONS, *TABLE_QUESTIONS, *MULTIPAGE_QUESTIONS]
    with HARD_QA_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    return rows


def load_hard_questions() -> list[dict]:
    if not HARD_QA_PATH.exists() or not (HARD_DIR / "policy_table.pdf").exists():
        build_hard_benchmark()
    rows = []
    with HARD_QA_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows
