"""ChromaDB wrapper.

Why Chroma (and not FAISS): it persists to disk, stores metadata next to each
vector and supports filtering/deleting by metadata out of the box. FAISS is
faster at very large scale but would need us to build all of that ourselves.

Chroma's cosine space returns a *distance* (1 - cosine similarity), so we
convert back to a similarity score where higher means more relevant.
"""

import time
from pathlib import Path

import chromadb

COLLECTION = "enterprise_docs"
UPSERT_BATCH = 500


def _clean_metadata(*parts: dict) -> dict:
    """Chroma rejects None values, so drop them (e.g. 'page' for DOCX files)."""
    merged: dict = {}
    for part in parts:
        merged.update(part)
    return {k: v for k, v in merged.items() if v is not None}


class VectorStore:
    def __init__(self, embedder, persist_dir="chroma_db", collection_name=COLLECTION, client=None):
        self.embedder = embedder
        self.client = client or chromadb.PersistentClient(path=str(Path(persist_dir)))
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    # ---- writing -------------------------------------------------------
    def add_chunks(self, chunks: list[dict], uploaded_at: str | None = None) -> int:
        """Embed and store chunks. Embeds everything first, so a failed
        embedding call never leaves a half-indexed document behind."""
        if not chunks:
            return 0
        texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed_documents(texts)
        stamp = uploaded_at or time.strftime("%Y-%m-%d %H:%M:%S")
        for start in range(0, len(chunks), UPSERT_BATCH):
            part = slice(start, start + UPSERT_BATCH)
            self.collection.upsert(
                ids=[c["id"] for c in chunks[part]],
                embeddings=vectors[part],
                documents=texts[part],
                metadatas=[
                    _clean_metadata(c["metadata"], {"uploaded_at": stamp}) for c in chunks[part]
                ],
            )
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove every chunk of a document. Returns how many were deleted."""
        found = self.collection.get(where={"doc_id": doc_id}, include=[])
        ids = found["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    # ---- reading -------------------------------------------------------
    def has_document(self, doc_id: str) -> bool:
        found = self.collection.get(where={"doc_id": doc_id}, limit=1, include=[])
        return len(found["ids"]) > 0

    def count(self) -> int:
        return self.collection.count()

    def list_documents(self) -> list[dict]:
        found = self.collection.get(include=["metadatas"])
        docs: dict[str, dict] = {}
        for meta in found["metadatas"]:
            entry = docs.setdefault(
                meta["doc_id"],
                {
                    "doc_id": meta["doc_id"],
                    "source": meta.get("source"),
                    "uploaded_at": meta.get("uploaded_at"),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["uploaded_at"] or "", reverse=True)

    def search(self, query: str, top_k: int = 5, doc_ids: list[str] | None = None) -> list[dict]:
        """Return the top_k most similar chunks, best first.

        Each hit: {"id", "text", "metadata", "score"} where score is cosine
        similarity (higher = more relevant). Step 3 uses it for refusal."""
        total = self.collection.count()
        if total == 0:
            return []
        query_vector = self.embedder.embed_query(query)
        kwargs = {}
        if doc_ids:
            kwargs["where"] = {"doc_id": {"$in": list(doc_ids)}}
        result = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
            **kwargs,
        )
        hits = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append({"id": chunk_id, "text": text, "metadata": meta, "score": 1.0 - distance})
        return hits
