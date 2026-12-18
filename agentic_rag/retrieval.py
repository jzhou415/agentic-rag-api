"""Hybrid retrieval: vector search + BM25, fused with reciprocal rank fusion.

Same shape as the RagBenchmarkPlatform's hybrid rung: Chroma cosine
top-k plus BM25 keyword top-k over the stored chunk texts, fused with RRF
(k=60). The BM25 index is built from the store at Retriever construction —
fine for a scaffold-sized corpus; rebuilding it per query would be wasteful
and rebuilding it per server start is the documented trade-off (see README).

`rrf_fuse` and `format_for_prompt` are pure and unit-tested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .config import Settings
from .embeddings import Embedder

_RRF_K = 60
_TOKEN_RE = re.compile(r"\w+")


@dataclass
class RetrievedChunk:
    id: str
    text: str
    source: str
    page: int
    score: float  # RRF rank score — ordering only, NOT a relevance measure
    via: str  # "vector", "bm25", or "both"
    # Raw relevance signals, preserved for the relevance gate and for
    # observability. None when that signal did not produce the chunk.
    vector_similarity: float | None = None  # cosine similarity, 1 - distance
    bm25_score: float | None = None


def rrf_fuse(ranked_lists: list[list[str]], k: int = _RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion over id lists. Returns [(id, score)] by score desc."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def format_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Numbered context block with citable sources, for the agent's prompt."""
    lines = []
    for i, chunk in enumerate(chunks, start=1):
        page = f", p. {chunk.page}" if chunk.page and chunk.page > 0 else ""
        lines.append(f"[{i}] {chunk.source}{page} (chunk {chunk.id}):\n{chunk.text}")
    return "\n\n".join(lines)


class Retriever:
    def __init__(self, settings: Settings, store=None) -> None:  # type: ignore[no-untyped-def]
        self.settings = settings
        if store is None:
            from .vectorstore import CorpusStore  # lazy: pure helpers need no Chroma

            store = CorpusStore(settings)
        self.store = store
        self.embedder = Embedder(settings)
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[dict] = []
        if settings.retrieval_use_bm25:
            self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        chunks = self.store.all_chunks()
        self._bm25_chunks = chunks
        tokenized = [_TOKEN_RE.findall(c["text"].lower()) for c in chunks]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    @property
    def count(self) -> int:
        return self.store.count()

    def retrieve(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or self.settings.retrieval_top_k
        if self.count == 0:
            return []

        vector_hits = self.store.query_vector(self.embedder.embed_query(query), n_results=k)
        rankings: list[list[str]] = [[h["id"] for h in vector_hits]]
        by_id = {h["id"]: h for h in vector_hits}
        via: dict[str, str] = {h["id"]: "vector" for h in vector_hits}
        similarity: dict[str, float] = {
            h["id"]: 1.0 - h["distance"]
            for h in vector_hits
            if h.get("distance") is not None
        }
        bm25_raw: dict[str, float] = {}

        if self._bm25 is not None and self._bm25_chunks:
            scores = self._bm25.get_scores(_TOKEN_RE.findall(query.lower()))
            ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            bm25_ids = [self._bm25_chunks[i]["id"] for i in ranked_idx if scores[i] > 0]
            bm25_raw = {
                self._bm25_chunks[i]["id"]: float(scores[i]) for i in ranked_idx
            }
            rankings.append(bm25_ids)
            for chunk_id in bm25_ids:
                via[chunk_id] = "both" if chunk_id in via else "bm25"
                if chunk_id not in by_id:
                    match = next(c for c in self._bm25_chunks if c["id"] == chunk_id)
                    by_id[chunk_id] = match

        fused = rrf_fuse(rankings)[:k]
        chunks = [
            RetrievedChunk(
                id=chunk_id,
                text=by_id[chunk_id]["text"],
                source=by_id[chunk_id]["source"],
                page=by_id[chunk_id]["page"],
                score=round(score, 4),
                via=via.get(chunk_id, "vector"),
                vector_similarity=similarity.get(chunk_id),
                bm25_score=bm25_raw.get(chunk_id),
            )
            for chunk_id, score in fused
        ]
        return self._apply_relevance_gate(chunks)

    def _apply_relevance_gate(
        self, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Drop chunks failing every enabled relevance floor.

        The RRF `score` cannot be thresholded (it depends only on rank),
        so the gate uses the raw signals. A signal only rescues a chunk
        when its floor is enabled (> 0); both floors at 0 = gate off.
        """
        min_sim = self.settings.retrieval_min_similarity
        min_bm25 = self.settings.retrieval_min_bm25
        if min_sim <= 0 and min_bm25 <= 0:
            return chunks

        def keep(chunk: RetrievedChunk) -> bool:
            if (
                min_sim > 0
                and chunk.vector_similarity is not None
                and chunk.vector_similarity >= min_sim
            ):
                return True
            return (
                min_bm25 > 0
                and chunk.bm25_score is not None
                and chunk.bm25_score >= min_bm25
            )

        return [chunk for chunk in chunks if keep(chunk)]
