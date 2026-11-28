"""Unit tests for ingestion (local file I/O only, no PDF/model calls)."""

from pathlib import Path

from agentic_rag.ingestion import discover_docs, load_corpus, load_file


def test_load_txt_and_md(tmp_path: Path):
    (tmp_path / "a.txt").write_text("hello world")
    (tmp_path / "b.md").write_text("# title\n\nbody text")
    docs = load_corpus(tmp_path)
    assert len(docs) == 2
    assert {d.source for d in docs} == {str(tmp_path / "a.txt"), str(tmp_path / "b.md")}
    assert all(d.page is None for d in docs)


def test_discover_recursive_and_sorted(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "z.txt").write_text("z")
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "skip.png").write_bytes(b"\x89PNG")
    found = discover_docs(tmp_path)
    assert found == [tmp_path / "a.txt", tmp_path / "sub" / "z.txt"]


def test_discover_missing_dir_returns_empty(tmp_path: Path):
    assert discover_docs(tmp_path / "nope") == []


def test_load_file_rejects_unsupported(tmp_path: Path):
    p = tmp_path / "x.csv"
    p.write_text("a,b")
    try:
        load_file(p)
    except ValueError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("expected ValueError")
