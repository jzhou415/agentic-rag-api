"""Ingest CLI: index documents into the Chroma corpus.

    python ingest.py                  # index ./corpus (default)
    python ingest.py --docs ./my-docs --reset   # rebuild from scratch

Pipeline: discover -> load -> chunk (1000/200) -> embed
(text-embedding-3-small) -> upsert into the persistent Chroma collection.
Re-running without --reset adds new chunks; use --reset to rebuild cleanly
after changing chunking or the corpus.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from agentic_rag.chunking import chunk_corpus
from agentic_rag.config import Settings
from agentic_rag.embeddings import Embedder
from agentic_rag.ingestion import discover_docs, load_corpus
from agentic_rag.telemetry import get_logger, log_event
from agentic_rag.vectorstore import CorpusStore

load_dotenv()
logger = get_logger("agentic_rag.ingest")


def main() -> int:
    parser = argparse.ArgumentParser(description="Index documents into the RAG corpus")
    parser.add_argument("--docs", default=None, help="corpus directory (default: CORPUS_DIR)")
    parser.add_argument("--reset", action="store_true", help="delete the existing collection first")
    args = parser.parse_args()

    settings = Settings.from_env()
    corpus_dir = args.docs or settings.corpus_dir

    files = discover_docs(corpus_dir)
    if not files:
        print(f"no supported documents found in {corpus_dir} (.txt/.md/.pdf)", file=sys.stderr)
        return 1

    docs = load_corpus(corpus_dir)
    chunks = chunk_corpus(docs, settings.chunk_size, settings.chunk_overlap)
    print(f"{len(files)} files -> {len(docs)} documents -> {len(chunks)} chunks")

    store = CorpusStore(settings)
    if args.reset:
        store.reset()
        print("existing collection cleared")
    embedder = Embedder(settings)
    vectors = embedder.embed([c.text for c in chunks])
    store.upsert(chunks, vectors)

    total = store.count()
    log_event(logger, "ingest_done", files=len(files), chunks=len(chunks), total_in_store=total)
    print(f"indexed {len(chunks)} chunks ({total} total in collection '{settings.chroma_collection}')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
