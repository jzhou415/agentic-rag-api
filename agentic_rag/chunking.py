"""Chunking: split Documents into retrieval-sized chunks.

Same shape as the RagBenchmarkPlatform: LangChain's
RecursiveCharacterTextSplitter, 1000 characters with 200 overlap by
default. Chunk ids follow the platform's convention —
`<stem>_p<page>_c<nn>` (page omitted for flat text files) — so a citation in
an answer maps back to an exact chunk in the store.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .ingestion import Document


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    page: int | None = None
    # SHA-256 of the source file's bytes at ingest time; lets ingestion
    # skip unchanged files. None for chunks built outside ingestion.
    source_hash: str | None = None


def make_chunk_id(source: str, page: int | None, index: int) -> str:
    # Include the parent folder: same-named files in different corpus
    # folders (README.md everywhere) must not collide in the store.
    parts = [p for p in source.replace("\\", "/").split("/") if p]
    stem = parts[-1].rsplit(".", 1)[0] if parts else "chunk"
    parent = parts[-2] if len(parts) >= 2 else ""
    prefix = f"{parent}_{stem}" if parent else stem
    page_part = f"_p{page}" if page is not None else ""
    return f"{prefix}{page_part}_c{index:02d}"


def chunk_document(doc: Document, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    pieces = splitter.split_text(doc.text)
    return [
        Chunk(
            id=make_chunk_id(doc.source, doc.page, i),
            text=piece,
            source=doc.source,
            page=doc.page,
        )
        for i, piece in enumerate(pieces)
    ]


def chunk_corpus(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return chunks
