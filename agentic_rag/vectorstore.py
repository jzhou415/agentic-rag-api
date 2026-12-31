"""Vector store: a persistent local Chroma collection for chunk embeddings.

Chroma metadata must be flat scalars, so each chunk is stored with
`source` (str) and `page` (int, -1 when unknown). The store knows nothing
about chunking or embedding — ingest.py owns that pipeline; this module
only persists vectors and answers nearest-neighbour queries.
"""

from __future__ import annotations

from .chunking import Chunk
from .config import Settings


class CorpusStore:
    def __init__(self, settings: Settings) -> None:
        import chromadb  # lazy: importing the store module needs no Chroma install

        self.client = chromadb.PersistentClient(path=settings.chroma_dir)
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        # collection.upsert, not add: add() silently ignores existing ids,
        # which made re-ingesting an edited file a no-op.
        self.collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "page": c.page if c.page is not None else -1,
                    "file_hash": c.source_hash or "",
                }
                for c in chunks
            ],
        )

    def source_index(self) -> dict[str, dict]:
        """Per-source chunk count and stored file hash.

        Lets ingestion skip files whose content hash is unchanged.
        Sources are normalized to forward slashes so stores written on
        Windows (corpus\\documents\\...) match posix paths.
        """
        res = self.collection.get(include=["metadatas"])
        index: dict[str, dict] = {}
        for meta in res["metadatas"]:
            meta = meta or {}
            source = str(meta.get("source", "")).replace("\\", "/")
            entry = index.setdefault(source, {"chunks": 0, "file_hash": ""})
            entry["chunks"] += 1
            if meta.get("file_hash"):
                entry["file_hash"] = meta["file_hash"]
        return index

    def delete_by_sources(self, sources: list[str]) -> int:
        """Delete every chunk whose source matches (either slash style)."""
        if not sources:
            return 0
        variants = set()
        for source in sources:
            variants.add(source)
            variants.add(source.replace("/", "\\"))
        res = self.collection.get(
            where={"source": {"$in": sorted(variants)}}, include=[]
        )
        ids = res["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def query_vector(self, query_embedding: list[float], n_results: int = 5) -> list[dict]:
        """Nearest chunks by embedding. Returns dicts with id/text/source/page/distance."""
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for i, chunk_id in enumerate(res["ids"][0]):
            meta = res["metadatas"][0][i] or {}
            out.append(
                {
                    "id": chunk_id,
                    "text": res["documents"][0][i],
                    "source": meta.get("source", ""),
                    "page": meta.get("page", -1),
                    "distance": res["distances"][0][i],
                }
            )
        return out

    def all_chunks(self) -> list[dict]:
        """Every stored chunk (id/text/source/page). Used to build the BM25 index."""
        res = self.collection.get(include=["documents", "metadatas"])
        out = []
        for i, chunk_id in enumerate(res["ids"]):
            meta = res["metadatas"][i] or {}
            out.append(
                {
                    "id": chunk_id,
                    "text": res["documents"][i],
                    "source": meta.get("source", ""),
                    "page": meta.get("page", -1),
                }
            )
        return out

    def count(self) -> int:
        return self.collection.count()

    def reset(self) -> None:
        self.client.delete_collection(name=self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )
