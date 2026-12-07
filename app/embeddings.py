"""Gemini embeddings with batching and retry.

Gemini embeddings accept a task type. We use RETRIEVAL_DOCUMENT for chunks
and RETRIEVAL_QUERY for questions, which improves search quality because the
two sides of a search are embedded differently.
"""

import logging
import time

log = logging.getLogger(__name__)

DOC_TASK = "RETRIEVAL_DOCUMENT"
QUERY_TASK = "RETRIEVAL_QUERY"

# HTTP codes that will never succeed on retry (bad key, bad model name, bad request).
NON_RETRYABLE_CODES = {400, 401, 403, 404}


class EmbeddingError(RuntimeError):
    pass


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-embedding-001",
        client=None,
        batch_size: int = 100,
        max_retries: int = 4,
        sleep=time.sleep,
    ):
        if client is None:
            if not api_key:
                raise EmbeddingError(
                    "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
                )
            from google import genai  # imported here so tests can run without the SDK

            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._sleep = sleep

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, DOC_TASK)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], QUERY_TASK)[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size], task_type))
        return vectors

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config={"task_type": task_type},
                )
                vectors = [list(e.values) for e in response.embeddings]
                if len(vectors) != len(batch):
                    raise EmbeddingError(
                        f"Expected {len(batch)} embeddings, got {len(vectors)}"
                    )
                return vectors
            except Exception as exc:
                code = getattr(exc, "code", None)
                last_try = attempt == self.max_retries
                if code in NON_RETRYABLE_CODES or last_try:
                    raise EmbeddingError(f"Embedding request failed: {exc}") from exc
                delay = 2**attempt  # 1s, 2s, 4s, 8s (covers rate limits and brief outages)
                log.warning("Embedding attempt %d failed (%s); retrying in %ss", attempt + 1, exc, delay)
                self._sleep(delay)
        raise EmbeddingError("unreachable")  # pragma: no cover
