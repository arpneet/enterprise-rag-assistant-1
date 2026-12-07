from types import SimpleNamespace

import pytest

from app.embeddings import DOC_TASK, QUERY_TASK, EmbeddingError, GeminiEmbedder


class FakeClient:
    """Mimics client.models.embed_content(...). `failures` is a list of
    exceptions to raise first, one per call, before succeeding."""

    def __init__(self, failures=None):
        self.calls = []
        self._failures = list(failures or [])
        self.models = SimpleNamespace(embed_content=self._embed_content)

    def _embed_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self._failures:
            raise self._failures.pop(0)
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(len(t)), 1.0]) for t in contents]
        )


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"error {code}")
        self.code = code


def make(client, **kwargs):
    sleeps = []
    embedder = GeminiEmbedder(client=client, sleep=sleeps.append, **kwargs)
    return embedder, sleeps


def test_batches_and_keeps_order():
    client = FakeClient()
    embedder, _ = make(client, batch_size=100)
    texts = ["x" * i for i in range(1, 251)]
    vectors = embedder.embed_documents(texts)
    assert [len(c["contents"]) for c in client.calls] == [100, 100, 50]
    assert [v[0] for v in vectors] == [float(i) for i in range(1, 251)]


def test_uses_different_task_types_for_documents_and_queries():
    client = FakeClient()
    embedder, _ = make(client)
    embedder.embed_documents(["a chunk"])
    embedder.embed_query("a question")
    assert client.calls[0]["config"]["task_type"] == DOC_TASK
    assert client.calls[1]["config"]["task_type"] == QUERY_TASK


def test_empty_input_makes_no_calls():
    client = FakeClient()
    embedder, _ = make(client)
    assert embedder.embed_documents([]) == []
    assert client.calls == []


def test_retries_transient_errors_with_backoff():
    client = FakeClient(failures=[ApiError(429), ApiError(503)])
    embedder, sleeps = make(client)
    assert embedder.embed_query("hello") == [5.0, 1.0]
    assert len(client.calls) == 3
    assert sleeps == [1, 2]


def test_does_not_retry_bad_key_or_bad_request():
    client = FakeClient(failures=[ApiError(403)])
    embedder, sleeps = make(client)
    with pytest.raises(EmbeddingError):
        embedder.embed_query("hello")
    assert len(client.calls) == 1
    assert sleeps == []


def test_gives_up_after_max_retries():
    client = FakeClient(failures=[ApiError(500)] * 10)
    embedder, _ = make(client, max_retries=2)
    with pytest.raises(EmbeddingError):
        embedder.embed_query("hello")
    assert len(client.calls) == 3


def test_missing_api_key_gives_clear_error():
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbedder(api_key="")
