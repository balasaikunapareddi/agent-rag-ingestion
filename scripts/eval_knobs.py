"""The hood-open eval: what do the knobs Google hides actually do?

Runs the same scripted questions against the same corpus under different
segmentation settings — token-window at 150 and 500 tokens, and per-page —
and reports, per setting, how often the top hit contains the known fact on
the known page (hit@1 / hit@3), plus the average fused score margin.

    python scripts/eval_knobs.py            # offline, stub embedder
    EVAL_REAL_EMBEDDINGS=1 python scripts/eval_knobs.py   # real Gemini

This is the point of the project in one script: when retrieval quality
drops, you can see which knob moved it.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_docs import CORPUS_META, QUESTIONS, make_corpus

from agent_rag_ingestion import RagStore, StubEmbedder
from agent_rag_ingestion.embeddings import GeminiEmbedder


def _hit_ok(hit, expected: str, source: str, page: int) -> bool:
    if hit.source != source or expected not in hit.text:
        return False
    if hit.start_page is None:
        return True
    return (hit.start_page or 0) <= page <= (hit.end_page or 0)


def evaluate(store: RagStore) -> dict:
    hit1 = hit3 = 0
    for question, expected, source, page in QUESTIONS:
        hits = store.search(question, top_k=3)
        if hits and _hit_ok(hits[0], expected, source, page):
            hit1 += 1
        if any(_hit_ok(h, expected, source, page) for h in hits):
            hit3 += 1
    n = len(QUESTIONS)
    return {"hit@1": f"{hit1}/{n}", "hit@3": f"{hit3}/{n}"}


def main() -> int:
    real = os.environ.get("EVAL_REAL_EMBEDDINGS") == "1"
    embedder = GeminiEmbedder() if real else StubEmbedder()
    print(f"embedder: {embedder.name}")
    settings = [
        ("token-window, 60 tokens", {"strategy": "token-window", "chunk_tokens": 60}),
        ("token-window, 150 tokens", {"strategy": "token-window", "chunk_tokens": 150}),
        ("token-window, 500 tokens", {"strategy": "token-window", "chunk_tokens": 500}),
        ("per-page", {"strategy": "per-page", "chunk_tokens": 300}),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        corpus = make_corpus(Path(tmp) / "corpus")
        for label, kwargs in settings:
            store = RagStore(
                Path(tmp) / f"{label.split(',')[0]}-{kwargs['chunk_tokens']}.db",
                embedder=embedder,
                **kwargs,
            )
            for name, meta in CORPUS_META.items():
                store.ingest(corpus / name, metadata=meta)
            result = evaluate(store)
            stats = store.stats()
            print(
                f"  {label:28s} hit@1 {result['hit@1']}  hit@3 {result['hit@3']}"
                f"  ({stats['segments']} segments)"
            )
            store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
