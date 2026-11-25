"""Embedding models: the second knob Google hides (theirs is fixed).

Two implementations behind one small interface:

- :class:`GeminiEmbedder` — real embeddings via LiteLLM. The model is
  configurable (env ``EMBEDDING_MODEL``, default ``gemini-embedding-001``);
  Google's managed service pins you to one model, this one does not.
- :class:`StubEmbedder` — a deterministic, dependency-free embedder for
  offline tests and demos. It hashes tokens into a fixed-size vector, so
  texts that share words land near each other. It is *not* a semantic model
  and the README says so; it exists so the whole pipeline can be tested
  without a key.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Protocol, runtime_checkable

from .tokenizer import tokenize

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"  # env EMBEDDING_MODEL overrides


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class StubEmbedder:
    """Deterministic hashed-token embedder for offline use."""

    name = "stub-hash"

    def __init__(self, dim: int = 2048):
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in tokenize(text.lower()):
                digest = hashlib.md5(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                vec[bucket] += 1.0
                # A second bucket from a different slice spreads collisions.
                bucket2 = int.from_bytes(digest[5:9], "little") % self.dim
                vec[bucket2] += 0.5
            out.append(_normalize(vec))
        return out


class GeminiEmbedder:
    """Real Gemini embeddings through LiteLLM (model is configurable)."""

    def __init__(self, model: str | None = None, dim: int | None = None):
        # Read at construction, not import: setting EMBEDDING_MODEL after
        # the package is imported must still take effect.
        self.model = model or os.environ.get(
            "EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        self.name = f"gemini:{self.model}"
        self._dim = dim
        self._litellm_model = (
            self.model if "/" in self.model else f"gemini/{self.model}"
        )

    @property
    def dim(self) -> int:
        return self._dim or 0  # learned from the first response

    def embed(self, texts: list[str]) -> list[list[float]]:
        import litellm

        vectors: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            kwargs: dict = {"model": self._litellm_model, "input": batch}
            if self._dim:
                kwargs["dimensions"] = self._dim
            resp = litellm.embedding(**kwargs)
            for item in resp.data:
                vectors.append([float(x) for x in item["embedding"]])
        if vectors and not self._dim:
            self._dim = len(vectors[0])
        return vectors


def default_embedder() -> Embedder:
    """Gemini when a key is present, otherwise the offline stub."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return GeminiEmbedder()
    return StubEmbedder()
