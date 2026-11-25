"""Hybrid search: semantic (vector) + full-text (BM25), fused.

Google's service does hybrid search behind a fixed configuration. Here the
fusion weights are parameters, the per-signal scores are returned on every
hit (so you can see *why* something ranked), and reranking is a toggle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .bm25 import BM25Index


@dataclass
class SegmentRow:
    segment_id: int
    doc_name: str
    text: str
    start_page: int | None
    end_page: int | None
    start_time: float | None
    end_time: float | None
    metadata: dict
    embedding: list[float] | None


@dataclass
class SearchHit:
    text: str
    source: str
    score: float
    semantic_score: float
    bm25_score: float
    start_page: int | None = None
    end_page: int | None = None
    start_time: float | None = None
    end_time: float | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        if self.start_time is not None:
            return f"{self.source} @ {_fmt_time(self.start_time)}–{_fmt_time(self.end_time)}"
        if self.start_page is not None:
            if self.end_page and self.end_page != self.start_page:
                return f"{self.source}, pp. {self.start_page}–{self.end_page}"
            return f"{self.source}, p. {self.start_page}"
        return self.source

    def as_dict(self) -> dict:
        return {
            "text": self.text,
            "source": self.source,
            "citation": self.citation,
            "score": round(self.score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "start_page": self.start_page,
            "end_page": self.end_page,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "metadata": self.metadata,
        }


def _fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    total = int(round(seconds))
    if total >= 3600:
        return f"{total // 3600}:{(total % 3600) // 60:02d}:{total % 60:02d}"
    return f"{total // 60:02d}:{total % 60:02d}"


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0 if hi > 0 else 0.0 for _ in values]
    return [(v - lo) / (hi - lo) for v in values]


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        # Almost always means the embedding model changed against an
        # existing store. Fail loudly instead of scoring garbage.
        raise ValueError(
            f"embedding dimension mismatch: query has {len(a)}, "
            f"stored segment has {len(b)} — re-ingest with one model"
        )
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5 or 1.0
    nb = sum(y * y for y in b) ** 0.5 or 1.0
    return dot / (na * nb)


def hybrid_search(
    rows: list[SegmentRow],
    query: str,
    query_embedding: list[float] | None,
    top_k: int = 5,
    semantic_weight: float = 0.7,
    bm25_weight: float = 0.3,
) -> list[SearchHit]:
    """Fuse vector and BM25 rankings over pre-filtered segment rows."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if semantic_weight < 0 or bm25_weight < 0:
        raise ValueError(
            f"fusion weights must be >= 0, got semantic={semantic_weight}, "
            f"bm25={bm25_weight}"
        )
    if not rows:
        return []
    bm25 = BM25Index([r.text for r in rows])
    bm25_raw = bm25.scores(query)
    if query_embedding is not None:
        sem_raw = [
            _cosine(query_embedding, r.embedding) if r.embedding else 0.0 for r in rows
        ]
    else:
        sem_raw = [0.0] * len(rows)
    # Relevance floor: a segment with no signal at all — no lexical overlap
    # and no positive semantic similarity — is not a hit, however empty the
    # store is. Without this, search returns *something* for every query
    # and "the documents don't contain the answer" can never be detected.
    candidates = [
        i for i in range(len(rows)) if sem_raw[i] > 0 or bm25_raw[i] > 0
    ]
    if not candidates:
        return []
    sem_n = _normalize([sem_raw[i] for i in candidates])
    bm25_n = _normalize([bm25_raw[i] for i in candidates])
    total_w = (semantic_weight + bm25_weight) or 1.0
    hits: list[SearchHit] = []
    for j, i in enumerate(candidates):
        row = rows[i]
        fused = (
            semantic_weight * sem_n[j] + bm25_weight * bm25_n[j]
        ) / total_w
        hits.append(
            SearchHit(
                text=row.text,
                source=row.doc_name,
                score=fused,
                semantic_score=sem_raw[i],
                bm25_score=bm25_raw[i],
                start_page=row.start_page,
                end_page=row.end_page,
                start_time=row.start_time,
                end_time=row.end_time,
                metadata=row.metadata,
            )
        )
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]
