"""Ingest CLI: sync documents into the Chroma corpus.

    python ingest.py                  # sync ./corpus/documents (default)
    python ingest.py --docs ./my-docs # sync another folder
    python ingest.py --reset          # clear the collection first

Incremental: each file's content hash is stored with its chunks, so
re-running only re-embeds files that changed, adds new files, and
prunes chunks for files removed from the folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from agentic_rag.config import Settings
from agentic_rag.ingestion_service import sync_folder
from agentic_rag.telemetry import get_logger
from agentic_rag.vectorstore import CorpusStore

load_dotenv()
logger = get_logger("agentic_rag.ingest")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync documents into the RAG corpus")
    parser.add_argument("--docs", default=None, help="corpus directory (default: CORPUS_DIR)")
    parser.add_argument("--reset", action="store_true", help="delete the existing collection first")
    args = parser.parse_args()

    settings = Settings.from_env()
    folder = Path(args.docs or settings.corpus_dir)
    if not folder.is_dir():
        print(f"folder not found: {folder}", file=sys.stderr)
        return 1

    store = CorpusStore(settings)
    if args.reset:
        store.reset()
        print("existing collection cleared")
    try:
        report = sync_folder(settings, folder, store=store)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"{report['files_total']} files: {report['files_added']} added, "
        f"{report['files_updated']} updated, {report['files_unchanged']} unchanged, "
        f"{report['files_removed']} removed; {report['chunks_indexed']} chunks indexed, "
        f"{report['total_in_store']} total in collection '{settings.chroma_collection}'"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
