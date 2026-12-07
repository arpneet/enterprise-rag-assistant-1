import pytest

from app.config import Settings
from app.ingestion.loaders import EmptyDocumentError, UnsupportedFileTypeError
from app.ingestion.pipeline import FileTooLargeError, ingest_file


class FakeStore:
    def __init__(self):
        self.doc_ids = set()
        self.added = []

    def has_document(self, doc_id):
        return doc_id in self.doc_ids

    def add_chunks(self, chunks):
        self.added.append(chunks)
        self.doc_ids.add(chunks[0]["metadata"]["doc_id"])
        return len(chunks)


def write_txt(tmp_path, name="policy.txt", text="Annual leave is 24 days.\nSick leave needs a note."):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_ingests_a_file(tmp_path):
    store = FakeStore()
    result = ingest_file(write_txt(tmp_path), store)
    assert result["status"] == "ingested"
    assert result["source"] == "policy.txt"
    assert result["chunks"] == len(store.added[0]) >= 1
    assert store.added[0][0]["metadata"]["doc_id"] == result["doc_id"]


def test_same_content_is_skipped_even_with_a_new_name(tmp_path):
    store = FakeStore()
    ingest_file(write_txt(tmp_path, "a.txt"), store)
    again = ingest_file(write_txt(tmp_path, "b.txt"), store)
    assert again["status"] == "duplicate"
    assert again["chunks"] == 0
    assert len(store.added) == 1


def test_rejects_unsupported_type(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b")
    with pytest.raises(UnsupportedFileTypeError):
        ingest_file(path, FakeStore())


def test_rejects_oversized_file(tmp_path):
    with pytest.raises(FileTooLargeError):
        ingest_file(write_txt(tmp_path), FakeStore(), settings=Settings(max_upload_mb=0))


def test_empty_file_raises_and_stores_nothing(tmp_path):
    store = FakeStore()
    with pytest.raises(EmptyDocumentError):
        ingest_file(write_txt(tmp_path, text="   \n  "), store)
    assert store.added == []
