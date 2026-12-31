"""Unit tests for retrieval helpers (pure functions, no store/embeddings)."""

from agentic_rag.chunking import make_chunk_id
from agentic_rag.retrieval import RetrievedChunk, format_for_prompt, rrf_fuse


def test_make_chunk_id_pdf_page():
    assert make_chunk_id("docs/guide.pdf", 12, 3) == "docs_guide_p12_c03"


def test_make_chunk_id_flat_text():
    assert make_chunk_id("corpus/notes.md", None, 0) == "corpus_notes_c00"


def test_rrf_fuse_top_item_wins_both_lists():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert fused[0][0] == "a" or fused[0][0] == "b"  # both ranked #1 once
    ids = [chunk_id for chunk_id, _ in fused]
    assert set(ids) == {"a", "b", "c", "d"}
    # An id ranked first in both lists beats one ranked first in one list.
    fused2 = rrf_fuse([["x", "y"], ["x", "z"]])
    assert fused2[0][0] == "x"


def test_rrf_fuse_empty():
    assert rrf_fuse([]) == []


def test_format_for_prompt_numbers_and_cites_sources():
    chunks = [
        RetrievedChunk(id="corpus_notes_c00", text="alpha", source="corpus/notes.md", page=-1, score=0.02, via="vector"),
        RetrievedChunk(id="guide_p2_c01", text="beta", source="docs/guide.pdf", page=2, score=0.01, via="both"),
    ]
    out = format_for_prompt(chunks)
    assert "[1] corpus/notes.md (chunk corpus_notes_c00):\nalpha" in out
    assert "[2] docs/guide.pdf, p. 2 (chunk guide_p2_c01):\nbeta" in out
