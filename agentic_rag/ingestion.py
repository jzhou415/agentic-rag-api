"""Document ingestion: discover and load corpus files into Documents.

Supported: .txt and .md (whole file = one document), .pdf (one document per
page, via pypdf — imported lazily so text-only use needs no PDF dependency).

A Document is the unit that gets chunked downstream. `page` is 1-based for
PDFs and None for flat text files. Nothing here calls an LLM or an
embedding model — loading is pure local I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    source: str  # file path as given, used in citations
    text: str
    page: int | None = None
    metadata: dict = field(default_factory=dict)


def discover_docs(corpus_dir: str | Path) -> list[Path]:
    """All supported files under corpus_dir, recursively, sorted."""
    root = Path(corpus_dir)
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)


def load_file(path: str | Path) -> list[Document]:
    """Load one file into one or more Documents (one per PDF page)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return [Document(source=str(path), text=path.read_text(encoding="utf-8"))]
    if suffix == ".pdf":
        from pypdf import PdfReader  # lazy: text-only corpora need no pypdf

        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(source=str(path), text=text, page=i))
        return docs
    raise ValueError(f"unsupported file type: {path.suffix} ({path})")


def load_corpus(corpus_dir: str | Path) -> list[Document]:
    """Load every supported file under corpus_dir."""
    docs: list[Document] = []
    for path in discover_docs(corpus_dir):
        docs.extend(load_file(path))
    return docs
