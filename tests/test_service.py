import json

import pytest

from app.config import Settings
from app.ingestion.loaders import EmptyDocumentError, UnsupportedFileTypeError
from app.ingestion.pipeline import FileTooLargeError
from app.rag import RagAssistant
from app.schemas import AskResponse
from app.service import KnowledgeService, safe_filename


class FakeStore:
    """In-memory stand-in for VectorStore."""

    def __init__(self, hits=None):
        self.hits = hits or []
        self.chunks = {}  # chunk id -> chunk
        self.search_calls = []

    def has_document(self, doc_id):
        return any(c["metadata"]["doc_id"] == doc_id for c in self.chunks.values())

    def add_chunks(self, chunks):
        for c in chunks:
            self.chunks[c["id"]] = c
        return len(chunks)

    def list_documents(self):
        docs = {}
        for c in self.chunks.values():
            m = c["metadata"]
            d = docs.setdefault(
                m["doc_id"], {"doc_id": m["doc_id"], "source": m["source"], "uploaded_at": "2026-12-07 10:00:00", "chunks": 0}
            )
            d["chunks"] += 1
        return list(docs.values())

    def delete_document(self, doc_id):
        ids = [i for i, c in self.chunks.items() if c["metadata"]["doc_id"] == doc_id]
        for i in ids:
            del self.chunks[i]
        return len(ids)

    def count(self):
        return len(self.chunks)

    def search(self, query, top_k=5, doc_ids=None):
        self.search_calls.append({"query": query, "doc_ids": doc_ids})
        return self.hits


class FakeGenerator:
    def __init__(self, *responses):
        self.responses = list(responses)

    def generate_json(self, system_instruction, prompt):
        return self.responses.pop(0)


HIT = {
    "id": "hr-0",
    "text": "Employees receive 24 days of annual leave each year.",
    "score": 0.82,
    "metadata": {"source": "hr_policy.pdf", "doc_id": "hr", "page": 4},
}
ANSWER = json.dumps({"answerable": True, "answer": "24 days.", "citations": ["C1"]})


def make_service(hits=None, *responses, settings=None):
    store = FakeStore(hits)
    assistant = RagAssistant(store, FakeGenerator(*responses))
    return KnowledgeService(store, assistant, settings or Settings())


# ---- filenames ---------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("policy.pdf", "policy.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\Handbook.docx", "Handbook.docx"),
        ("my report (final)!.pdf", "my report _final__.pdf"),
    ],
)
def test_safe_filename(raw, expected):
    assert safe_filename(raw, (".pdf", ".docx", ".txt")) == expected


@pytest.mark.parametrize("raw", ["malware.exe", "noextension", "", "...", "/"])
def test_safe_filename_rejects_bad_names(raw):
    with pytest.raises(UnsupportedFileTypeError):
        safe_filename(raw, (".pdf", ".docx", ".txt"))


# ---- upload / list / delete ------------------------------------------------------
def test_upload_uses_original_filename_as_source():
    service = make_service()
    result = service.upload("Leave Policy.txt", b"Annual leave is 24 days.\nSick leave needs a note.")
    assert result["status"] == "ingested" and result["source"] == "Leave Policy.txt"
    assert [d["source"] for d in service.list_documents()] == ["Leave Policy.txt"]
    assert service.stats() == {"documents": 1, "chunks": result["chunks"]}


def test_upload_same_content_twice_is_a_duplicate():
    service = make_service()
    service.upload("a.txt", b"Same content here.")
    again = service.upload("b.txt", b"Same content here.")
    assert again["status"] == "duplicate"
    assert service.stats()["documents"] == 1


def test_upload_rejects_bad_input():
    service = make_service()
    with pytest.raises(UnsupportedFileTypeError):
        service.upload("tool.exe", b"data")
    with pytest.raises(EmptyDocumentError):
        service.upload("empty.txt", b"")
    with pytest.raises(EmptyDocumentError):  # text file with no real content
        service.upload("blank.txt", b"   \n  ")
    with pytest.raises(FileTooLargeError):
        make_service(settings=Settings(max_upload_mb=0)).upload("big.txt", b"x")
    assert service.stats()["chunks"] == 0


def test_delete_document():
    service = make_service()
    doc_id = service.upload("a.txt", b"Some policy text.")["doc_id"]
    assert service.delete_document(doc_id) >= 1
    assert service.delete_document(doc_id) == 0
    assert service.list_documents() == []


# ---- ask ---------------------------------------------------------------------------
def test_ask_hides_retrieved_chunks_unless_debug_requested():
    service = make_service([HIT], ANSWER, ANSWER)
    assert service.ask("leave?")["retrieved"] == []
    assert len(service.ask("leave?", include_debug=True)["retrieved"]) == 1


def test_ask_passes_doc_filter_through():
    service = make_service([HIT], ANSWER)
    service.ask("leave?", doc_ids=["hr"])
    assert service.store.search_calls[0]["doc_ids"] == ["hr"]


def test_rag_results_match_the_api_schema():
    """Answered and refused results must both fit AskResponse, or the API would 500."""
    answered = make_service([HIT], ANSWER).ask("leave?", include_debug=True)
    refused = make_service([]).ask("anything?", include_debug=True)
    ok = AskResponse.model_validate(answered)
    no = AskResponse.model_validate(refused)
    assert ok.answerable and ok.citations[0].page == 4 and ok.retrieved[0].chunk_id == "hr-0"
    assert not no.answerable and no.top_score is None and no.citations == []
