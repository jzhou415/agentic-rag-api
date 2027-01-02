"""Tests for incremental ingestion sync and the /ingest endpoints.

Fake embedder, real Chroma in a temp dir: no API quota spent.
"""

import time

from fastapi.testclient import TestClient

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.ingestion_service import folder_status, sync_folder
from agentic_rag.vectorstore import CorpusStore

KEY = {"X-API-Key": "test-key"}


class FakeEmbedder:
    def __init__(self):
        self.calls = 0
        self.texts = 0

    def embed(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


def _settings(tmp_path):
    return Settings(
        api_keys={"test-key"},
        workflow_mode="crag",
        corpus_dir=str(tmp_path / "corpus" / "documents"),
        chroma_dir=str(tmp_path / "chroma"),
    )


def _folder(tmp_path):
    folder = tmp_path / "corpus" / "documents" / "handbook"
    folder.mkdir(parents=True)
    (folder / "vpn.md").write_text("# VPN\nUse GlobalProtect. " * 20,
                                   encoding="utf-8")
    (folder / "passwords.md").write_text("# Passwords\n14 characters. " * 20,
                                         encoding="utf-8")
    return folder


def test_sync_adds_then_skips_unchanged(tmp_path):
    settings = _settings(tmp_path)
    folder = _folder(tmp_path)
    store = CorpusStore(settings)
    embedder = FakeEmbedder()

    first = sync_folder(settings, folder, embedder=embedder, store=store)
    assert first["files_added"] == 2
    assert first["chunks_indexed"] > 0
    texts_after_first = embedder.texts

    second = sync_folder(settings, folder, embedder=embedder, store=store)
    assert second["files_unchanged"] == 2
    assert second["chunks_indexed"] == 0
    assert embedder.texts == texts_after_first  # nothing re-embedded


def test_sync_updates_changed_and_prunes_removed(tmp_path):
    settings = _settings(tmp_path)
    folder = _folder(tmp_path)
    store = CorpusStore(settings)
    embedder = FakeEmbedder()
    sync_folder(settings, folder, embedder=embedder, store=store)
    before = store.count()

    (folder / "vpn.md").write_text("# VPN\nUse the new gateway. " * 20,
                                   encoding="utf-8")
    (folder / "passwords.md").unlink()
    report = sync_folder(settings, folder, embedder=embedder, store=store)

    assert report["files_updated"] == 1
    assert report["files_removed"] == 1
    assert report["files_unchanged"] == 0
    assert store.count() < before
    texts = [c["text"] for c in store.all_chunks()]
    assert any("new gateway" in t for t in texts)
    assert not any("14 characters" in t for t in texts)


def test_folder_status_counts_store(tmp_path):
    settings = _settings(tmp_path)
    folder = _folder(tmp_path)
    store = CorpusStore(settings)
    assert folder_status(settings, "handbook", store=store)["chunks_in_store"] == 0
    sync_folder(settings, folder, embedder=FakeEmbedder(), store=store)
    status = folder_status(settings, "handbook", store=store)
    assert status["files_in_store"] == 2
    assert status["chunks_in_store"] > 0


# --- API ------------------------------------------------------------------------


def _client(tmp_path, runner, **overrides):
    settings = _settings(tmp_path)
    for key, value in overrides.items():
        setattr(settings, key, value)
    return TestClient(create_app(settings, ingest_runner=runner))


def _upload(client, **form):
    files = [
        ("files", ("vpn.md", b"# VPN\nUse GlobalProtect.", "text/markdown")),
        ("files", ("notes.txt", b"hello", "text/plain")),
    ]
    data = {"paths": ["handbook/vpn.md", "handbook/notes.txt"], **form}
    return client.post("/ingest/run", files=files, data=data, headers=KEY)


def _wait_done(client, job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/ingest/jobs/{job_id}", headers=KEY).json()
        if body["status"] != "running":
            return body
        time.sleep(0.02)
    raise AssertionError("ingest job did not finish")


def test_upload_saves_files_and_runs_job(tmp_path):
    def runner(settings, folder_dir, golden, progress):
        assert (folder_dir / "vpn.md").is_file()
        return {"folder": folder_dir.name, "files_added": 2}, None

    client = _client(tmp_path, runner)
    resp = _upload(client)
    assert resp.status_code == 202
    body = _wait_done(client, resp.json()["job_id"])
    assert body["status"] == "completed"
    assert body["report"]["files_added"] == 2


def test_upload_always_requires_api_key(tmp_path):
    runner = lambda *a: ({}, None)
    client = _client(tmp_path, runner)
    files = [("files", ("a.md", b"x", "text/markdown"))]
    assert client.post("/ingest/run", files=files,
                       data={"paths": ["f/a.md"]}).status_code == 401

    # Public demo mode: query/eval are open, ingestion still forces a key.
    public = _client(tmp_path, runner, auth_enabled=False)
    assert public.post("/ingest/run", files=files,
                       data={"paths": ["f/a.md"]}).status_code == 401
    assert public.post("/ingest/check",
                       json={"folder": "f", "files": []}).status_code == 401
    resp = public.post("/ingest/run", files=files,
                       data={"paths": ["f/a.md"]}, headers=KEY)
    assert resp.status_code == 202


def test_golden_exists_without_overwrite_conflicts(tmp_path, monkeypatch):
    import agentic_rag.api as api_module

    monkeypatch.setattr(api_module, "EVAL_DIR", tmp_path)
    (tmp_path / "golden_generated.yaml").write_text("[]", encoding="utf-8")
    client = _client(tmp_path, lambda *a: ({}, None))
    resp = _upload(client, generate_golden="true",
                   golden_filename="golden_generated.yaml")
    assert resp.status_code == 409
    resp = _upload(client, generate_golden="true",
                   golden_filename="golden_generated.yaml",
                   golden_overwrite="true")
    assert resp.status_code == 202
    _wait_done(client, resp.json()["job_id"])


def test_ingest_page_served(tmp_path):
    client = _client(tmp_path, lambda *a: ({}, None))
    resp = client.get("/ingest")
    assert resp.status_code == 200
    assert "Choose folder" in resp.text
    assert "API key" in resp.text


def test_upload_corpus_root_does_not_nest(tmp_path):
    """Choosing the corpus root ("documents") syncs into corpus/documents/
    itself instead of creating corpus/documents/documents/."""
    seen = {}

    def runner(settings, folder_dir, golden, progress):
        seen["folder_dir"] = folder_dir
        return {"folder": folder_dir.name}, None

    client = _client(tmp_path, runner)
    files = [("files", ("vpn.md", b"# VPN", "text/markdown"))]
    resp = client.post(
        "/ingest/run", files=files,
        data={"paths": ["documents/handbook/vpn.md"]}, headers=KEY,
    )
    assert resp.status_code == 202
    _wait_done(client, resp.json()["job_id"])
    corpus_root = tmp_path / "corpus" / "documents"
    assert seen["folder_dir"] == corpus_root
    assert (corpus_root / "handbook" / "vpn.md").is_file()
    assert not (corpus_root / "documents").exists()


def test_check_files_detects_change_before_ingest(tmp_path):
    from agentic_rag.ingestion_service import check_files, file_hash

    settings = _settings(tmp_path)
    folder = _folder(tmp_path)
    store = CorpusStore(settings)
    sync_folder(settings, folder, embedder=FakeEmbedder(), store=store)

    (folder / "vpn.md").write_text("# VPN\nChanged gateway. " * 20,
                                   encoding="utf-8")
    files = [
        {"path": "handbook/vpn.md", "sha256": file_hash(folder / "vpn.md")},
        {"path": "handbook/passwords.md",
         "sha256": file_hash(folder / "passwords.md")},
        {"path": "handbook/new.md", "sha256": "0" * 64},
    ]
    result = check_files(settings, "handbook", files, store=store)
    assert result["changed"] == ["handbook/vpn.md"]
    assert result["new"] == ["handbook/new.md"]
    assert result["unchanged_count"] == 1
