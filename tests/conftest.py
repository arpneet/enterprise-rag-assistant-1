import hashlib
import math
import re

import pytest


class FakeEmbedder:
    """Deterministic bag-of-words embedder so tests need no API key or network.
    Texts that share words get similar vectors, which is enough to test search."""

    dims = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dims
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()
