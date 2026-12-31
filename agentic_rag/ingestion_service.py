"""Incremental folder ingestion for the /ingest endpoints.

Sync semantics, no reset button: a folder upload is a snapshot. Each
file's SHA-256 is stored in its chunks' metadata; on the next sync,
unchanged files are skipped (no re-embedding), changed files have
their old chunks deleted and are re-indexed, new files are added, and
chunks whose source file is no longer in the folder are pruned.

Sources are stored as repo-relative posix paths
(corpus/documents/<folder>/<file>) so citations and matching work the
same on Windows and Linux.
"""

from __future__ import annotations

import hashlib
import threading
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .chunking import chunk_corpus
from .config import Settings
from .ingestion import discover_docs, load_file
from .telemetry import get_logger, log_event

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_name(path: Path) -> str:
    """Repo-relative posix source path stored in chunk metadata."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def folder_status(settings: Settings, folder: str, store=None) -> dict:  # type: ignore[no-untyped-def]
    """How much of one corpus folder is already in the store."""
    if store is None:
        from .vectorstore import CorpusStore

        store = CorpusStore(settings)
    prefix = f"{settings.corpus_dir.replace(chr(92), '/')}/{folder}/"
    if folder == Path(settings.corpus_dir).name:
        # The corpus root itself: everything under corpus/documents/.
        prefix = f"{settings.corpus_dir.replace(chr(92), '/')}/"
    files = 0
    chunks = 0
    for source, entry in store.source_index().items():
        if source.startswith(prefix):
            files += 1
            chunks += entry["chunks"]
    return {"folder": folder, "files_in_store": files, "chunks_in_store": chunks}


def check_files(
    settings: Settings,
    folder: str,
    files: list[dict],
    store=None,  # type: ignore[no-untyped-def]
) -> dict:
    """Compare browser-computed file hashes against the store.

    Lets the page show new/changed/unchanged before ingestion starts,
    using the same hash comparison the sync itself performs.
    `files` items: {"path": "<folder>/sub/file.md", "sha256": hex}.
    """
    if store is None:
        from .vectorstore import CorpusStore

        store = CorpusStore(settings)
    index = store.source_index()
    corpus = settings.corpus_dir.replace("\\", "/")
    result: dict[str, list[str]] = {"new": [], "changed": [], "unchanged": []}
    for item in files:
        rel = str(item.get("path", "")).replace("\\", "/")
        parts = [p for p in rel.split("/") if p not in ("", ".", "..")]
        if parts and parts[0] == Path(settings.corpus_dir).name:
            parts = parts[1:]
        source = f"{corpus}/{'/'.join(parts)}"
        existing = index.get(source)
        if existing is None:
            result["new"].append(rel)
        elif existing["file_hash"] and existing["file_hash"] == item.get("sha256"):
            result["unchanged"].append(rel)
        else:
            result["changed"].append(rel)
    return {
        "folder": folder,
        "new": result["new"],
        "changed": result["changed"],
        "unchanged_count": len(result["unchanged"]),
    }


def sync_folder(
    settings: Settings,
    folder_dir: Path,
    embedder=None,  # type: ignore[no-untyped-def]
    store=None,  # type: ignore[no-untyped-def]
    progress=None,  # type: ignore[no-untyped-def]
) -> dict:
    """Sync one folder into the store; only changed files are re-embedded."""
    if store is None:
        from .vectorstore import CorpusStore

        store = CorpusStore(settings)
    if embedder is None:
        from .embeddings import Embedder

        embedder = Embedder(settings)

    files = discover_docs(folder_dir)
    if not files:
        raise ValueError(f"no supported documents (.txt/.md/.pdf) in {folder_dir.name}")
    prefix = source_name(folder_dir) + "/"
    index = store.source_index()

    report = {
        "folder": folder_dir.name,
        "files_total": len(files),
        "files_unchanged": 0,
        "files_updated": 0,
        "files_added": 0,
        "files_removed": 0,
        "chunks_indexed": 0,
        "chunks_removed": 0,
    }
    seen_sources: set[str] = set()
    for i, path in enumerate(files, 1):
        source = source_name(path)
        seen_sources.add(source)
        digest = file_hash(path)
        existing = index.get(source)
        if progress is not None:
            progress(i - 1, len(files), path.name)
        if existing and existing["file_hash"] == digest:
            report["files_unchanged"] += 1
            continue
        docs = load_file(path)
        for doc in docs:
            doc.source = source
        chunks = chunk_corpus(docs, settings.chunk_size, settings.chunk_overlap)
        for chunk in chunks:
            chunk.source_hash = digest
        if existing:
            report["chunks_removed"] += store.delete_by_sources([source])
            report["files_updated"] += 1
        else:
            report["files_added"] += 1
        if chunks:
            vectors = embedder.embed([c.text for c in chunks])
            store.upsert(chunks, vectors)
            report["chunks_indexed"] += len(chunks)

    # Prune chunks for files that left the folder.
    stale = [s for s in index if s.startswith(prefix) and s not in seen_sources]
    if stale:
        report["files_removed"] = len(stale)
        report["chunks_removed"] += store.delete_by_sources(stale)

    report["total_in_store"] = store.count()
    log_event(logger, "ingest_sync_done", **report)
    return report


def generate_golden_file(
    folder_dir: Path,
    output_path: Path,
    count: int,
    overwrite: bool,
    synthesizer=None,  # type: ignore[no-untyped-def]
) -> dict:
    """Generate a golden dataset YAML from a folder, via the eval tooling."""
    import yaml

    from eval.gen_golden_set_from_context import build_synthesizer, generate_golden

    from .ingestion import load_corpus

    if output_path.exists() and not overwrite:
        raise FileExistsError(f"golden file already exists: {output_path.name}")
    docs = load_corpus(folder_dir)
    chunks = chunk_corpus(docs, chunk_size=1000, chunk_overlap=0)
    if not chunks:
        raise ValueError(f"no readable context found in {folder_dir.name}")
    questions = generate_golden(
        chunks, count, synthesizer or build_synthesizer("gpt-6-luna")
    )
    if not questions:
        raise ValueError("no grounded questions generated; file was not written")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w" if overwrite else "x", encoding="utf-8") as out:
        out.write("# DeepEval-generated draft: review questions and facts before evaluation.\n")
        yaml.safe_dump(questions, out, allow_unicode=True, sort_keys=False)
    return {"golden_file": output_path.name, "questions": len(questions)}


@dataclass
class IngestJob:
    id: str
    folder: str
    status: str = "running"  # running | completed | failed
    stage: str = "ingesting"  # ingesting | generating_golden | done
    progress_done: int = 0
    progress_total: int = 0
    current_file: str | None = None
    report: dict | None = None
    golden: dict | None = None
    error: str | None = None
    started_at: str = ""
    finished_at: str | None = None
    _extra: dict = field(default_factory=dict, repr=False)

    def public_dict(self) -> dict:
        return {
            "job_id": self.id,
            "status": self.status,
            "stage": self.stage,
            "folder": self.folder,
            "progress": {
                "done": self.progress_done,
                "total": self.progress_total,
                "current_file": self.current_file,
            },
            "report": self.report,
            "golden": self.golden,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class IngestJobManager:
    """One ingestion at a time; shares its lock with evaluation jobs so
    the corpus cannot change mid-evaluation."""

    def __init__(self, settings: Settings, lock: threading.Lock,
                 runner=None, on_complete=None) -> None:  # type: ignore[no-untyped-def]
        self.settings = settings
        self.lock = lock
        self.runner = runner  # injectable for tests
        self.on_complete = on_complete
        self._jobs: dict[str, IngestJob] = {}

    def start(self, folder_dir: Path, golden: dict | None) -> IngestJob:
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("another ingestion or evaluation is already running")
        job = IngestJob(
            id=uuid.uuid4().hex[:12],
            folder=folder_dir.name,
            started_at=datetime.now(UTC).isoformat(),
        )
        self._jobs[job.id] = job
        thread = threading.Thread(
            target=self._run, args=(job, folder_dir, golden), daemon=True
        )
        thread.start()
        log_event(logger, "ingest_job_started", job_id=job.id, folder=job.folder)
        return job

    def get(self, job_id: str) -> IngestJob | None:
        return self._jobs.get(job_id)

    def _run(self, job: IngestJob, folder_dir: Path, golden: dict | None) -> None:
        def progress(done: int, total: int, name: str) -> None:
            job.progress_done = done
            job.progress_total = total
            job.current_file = name

        try:
            if self.runner is not None:
                job.report, job.golden = self.runner(
                    self.settings, folder_dir, golden, progress
                )
            else:
                job.report = sync_folder(self.settings, folder_dir,
                                         progress=progress)
                job.progress_done = job.progress_total
                job.current_file = None
                if golden:
                    job.stage = "generating_golden"
                    job.golden = generate_golden_file(
                        folder_dir,
                        golden["output_path"],
                        golden["count"],
                        golden["overwrite"],
                    )
            job.stage = "done"
            job.status = "completed"
            if self.on_complete is not None:
                self.on_complete()
            log_event(logger, "ingest_job_completed", job_id=job.id)
        except Exception as exc:  # noqa: BLE001 -- job records its failure
            job.status = "failed"
            job.error = str(exc)
            logger.warning(f"ingest job {job.id} failed: {exc}")
        finally:
            job.finished_at = datetime.now(UTC).isoformat()
            self.lock.release()
