"""Vector store tests. They need chromadb; they are skipped automatically
where it is not installed (run `pip install -r requirements.txt` to enable)."""

import pytest

pytest.importorskip("chromadb")

from app.vectorstore import VectorStore  # noqa: E402


def chunk(doc_id, i, text, **meta):
    return {
        "id": f"{doc_id}-{i}",
        "text": text,
        "metadata": {"source": f"{doc_id}.pdf", "doc_id": doc_id, "chunk_index": i, **meta},
    }


@pytest.fixture
def store(tmp_path, fake_embedder):
    return VectorStore(fake_embedder, persist_dir=tmp_path / "db")


LEAVE = chunk("hr", 0, "Employees receive 24 days of annual leave each year.", page=4, section=None)
EXPENSE = chunk("hr", 1, "Expense claims need original receipts within 30 days.", page=9, section=None)
SECURITY = chunk("it", 0, "Passwords must be rotated every 90 days with two factor login.", page=2)


def test_search_returns_most_relevant_first(store):
    store.add_chunks([LEAVE, EXPENSE, SECURITY])
    hits = store.search("how many days of annual leave do I get", top_k=3)
    assert hits[0]["id"] == "hr-0"
    assert hits[0]["score"] > hits[-1]["score"]
    assert hits[0]["metadata"]["page"] == 4


def test_none_metadata_is_dropped_not_rejected(store):
    store.add_chunks([LEAVE])  # has section=None, which Chroma would reject if stored
    meta = store.search("annual leave", top_k=1)[0]["metadata"]
    assert "section" not in meta
    assert meta["source"] == "hr.pdf"
    assert "uploaded_at" in meta


def test_empty_store_returns_no_hits(store):
    assert store.search("anything") == []


def test_has_list_and_delete_document(store):
    store.add_chunks([LEAVE, EXPENSE, SECURITY])
    assert store.has_document("hr") and store.has_document("it")
    assert not store.has_document("missing")

    docs = {d["doc_id"]: d for d in store.list_documents()}
    assert docs["hr"]["chunks"] == 2 and docs["it"]["chunks"] == 1
    assert docs["hr"]["source"] == "hr.pdf"

    assert store.delete_document("hr") == 2
    assert not store.has_document("hr")
    assert all(h["metadata"]["doc_id"] == "it" for h in store.search("leave receipts", top_k=5))
    assert store.delete_document("hr") == 0


def test_search_can_be_limited_to_documents(store):
    store.add_chunks([LEAVE, EXPENSE, SECURITY])
    hits = store.search("days", top_k=5, doc_ids=["it"])
    assert {h["metadata"]["doc_id"] for h in hits} == {"it"}


def test_data_persists_on_disk(tmp_path, fake_embedder):
    VectorStore(fake_embedder, persist_dir=tmp_path / "db").add_chunks([LEAVE])
    reopened = VectorStore(fake_embedder, persist_dir=tmp_path / "db")
    assert reopened.count() == 1
    assert reopened.has_document("hr")


def test_reingesting_same_chunk_ids_does_not_duplicate(store):
    store.add_chunks([LEAVE])
    store.add_chunks([LEAVE])
    assert store.count() == 1
