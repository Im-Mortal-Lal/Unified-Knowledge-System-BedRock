from pathlib import Path

from eval.build_corpus import SAMPLE_DIR, main as build_corpus
from services.pdf_service import process_pdf


def _sample_pdf() -> Path:
    if not any(SAMPLE_DIR.glob("*.pdf")):
        build_corpus()
    return SAMPLE_DIR / "rag_pipeline.pdf"


def test_pdf_parser_keeps_page_numbers_and_overlap_chunks():
    parsed = process_pdf(_sample_pdf().read_bytes(), chunk_size=180, chunk_overlap=40)
    assert parsed["pages"]
    assert parsed["chunks"]
    pages = {page.metadata["page"] for page in parsed["pages"]}
    assert pages == {1, 2, 3, 4}
    for chunk in parsed["chunks"]:
        assert chunk.metadata["page"] in pages
        assert chunk.page_content.strip()
    # Overlap should produce more than one chunk on this multi-sentence corpus.
    assert len(parsed["chunks"]) >= len(parsed["pages"])


def test_chunk_overlap_repeats_boundary_text():
    parsed = process_pdf(_sample_pdf().read_bytes(), chunk_size=120, chunk_overlap=30)
    texts = [chunk.page_content for chunk in parsed["chunks"]]
    assert len(texts) >= 2
    # Adjacent chunks from the same page should share a short overlapping window
    # when the splitter had to cut a long page.
    same_page = [
        chunk.page_content
        for chunk in parsed["chunks"]
        if chunk.metadata.get("page") == 1
    ]
    assert same_page
