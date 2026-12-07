"""Route tests. They need fastapi and httpx; skipped automatically where those
are not installed (run `pip install -r requirements.txt` to enable)."""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.embeddings import EmbeddingError  # noqa: E402
from app.main import create_app  # noqa: E402
from app.rag import RagAssistant  # noqa: E402
from app.service import KnowledgeService  # noqa: E402
from test_service import ANSWER, HIT, FakeGenerator, FakeStore  # noqa: E402


def make_client(hits=None, responses=(), settings=None, store=None):
    store = store or FakeStore(hits)
    service = KnowledgeService(store, RagAssistant(store, FakeGenerator(*responses)), settings or Settings())
    return TestClient(create_app(service)), service


def upload(client, name="policy.txt", content=b"Annual leave is 24 days.\nSick leave needs a note."):
    return client.post("/documents", files={"file": (name, content, "text/plain")})


def test_health_works_before_the_service_exists():
    # no service passed in: health must not try to build Gemini clients
    from app.main import create_app as factory

    response = TestClient(factory()).get("/health")
    assert response.status_code == 200 and response.json()["status"] == "ok"


def test_upload_list_delete_flow():
    client, _ = make_client()
    created = upload(client)
    assert created.status_code == 201 and created.json()["status"] == "ingested"
    doc_id = created.json()["doc_id"]

    assert upload(client).status_code == 200  # same content again -> duplicate
    assert upload(client).json()["status"] == "duplicate"

    listing = client.get("/documents").json()
    assert [d["source"] for d in listing] == ["policy.txt"]
    assert client.get("/health").json()["documents"] == 1

    assert client.delete(f"/documents/{doc_id}").json()["deleted_chunks"] >= 1
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_upload_errors_map_to_http_codes():
    client, _ = make_client()
    assert upload(client, "tool.exe", b"data").status_code == 415
    assert upload(client, "empty.txt", b"").status_code == 422
    assert upload(client, "blank.txt", b"  \n ").status_code == 422
    too_big, _ = make_client(settings=Settings(max_upload_mb=0))
    assert upload(too_big, "big.txt", b"x").status_code == 413


def test_ask_returns_answer_with_citations():
    client, _ = make_client([HIT], [ANSWER])
    body = client.post("/ask", json={"question": "How many leave days?"}).json()
    assert body["answerable"] is True
    assert body["citations"][0]["source"] == "hr_policy.pdf" and body["citations"][0]["page"] == 4
    assert body["retrieved"] == []  # debug not requested


def test_ask_refuses_when_nothing_relevant():
    client, _ = make_client([])
    body = client.post("/ask", json={"question": "Who won the cricket world cup?", "include_debug": True}).json()
    assert body["answerable"] is False and body["reason"] == "no_relevant_context"


def test_ask_validates_input():
    client, _ = make_client([HIT], [ANSWER])
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 400
    assert client.post("/ask", json={}).status_code == 422


def test_ai_service_failures_become_502_without_leaking_details():
    class BrokenStore(FakeStore):
        def search(self, *args, **kwargs):
            raise EmbeddingError("Embedding request failed: API key AIza-secret invalid")

    client, _ = make_client(store=BrokenStore())
    response = client.post("/ask", json={"question": "leave?"})
    assert response.status_code == 502
    assert "AIza-secret" not in response.text
