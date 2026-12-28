"""Unit tests for Settings (env parsing only, no I/O)."""

import os

import pytest

from agentic_rag.config import Settings


def test_auth_enabled_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AUTH_ENABLED", raising=False)
    assert Settings.from_env().auth_enabled is True


def test_auth_disabled_by_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_ENABLED", "0")
    assert Settings.from_env().auth_enabled is False


def test_port_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PORT", "7860")
    assert Settings.from_env().port == 7860


def test_rag_defaults(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SETTINGS_TEST_UNRELATED", "preserved")
    for key in (
        "CORPUS_DIR", "CHROMA_DIR", "EMBEDDING_MODEL", "CHUNK_SIZE",
        "CHUNK_OVERLAP", "RETRIEVAL_TOP_K",
    ):
        monkeypatch.delenv(key, raising=False)
    s = Settings.from_env()
    assert (s.corpus_dir, s.chroma_dir, s.embedding_model) == (
        "corpus/documents",
        "data/chroma",
        "text-embedding-3-small",
    )
    assert (s.chunk_size, s.chunk_overlap, s.retrieval_top_k) == (1000, 200, 5)
    assert os.environ["SETTINGS_TEST_UNRELATED"] == "preserved"
