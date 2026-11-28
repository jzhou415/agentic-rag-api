"""Embeddings: OpenAI text embeddings for chunks and queries.

Default model is text-embedding-3-small — the same model the
RagBenchmarkPlatform uses. The client is created lazily on first use so
importing this module (e.g. in tests) needs no API key.
"""

from __future__ import annotations

from .config import Settings

_EMBED_BATCH = 100


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.model = settings.embedding_model
        self._client = None

    @property
    def client(self):  # type: ignore[no-untyped-def]
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI()
        return self._client

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, in API-sized sub-batches."""
        vectors: list[list[float]] = []
        for i in range(0, len(texts), _EMBED_BATCH):
            batch = texts[i : i + _EMBED_BATCH]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend([list(d.embedding) for d in resp.data])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]
