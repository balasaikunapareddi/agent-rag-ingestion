"""Live test: real Gemini embeddings + real chat model, scripted questions.

Run through the Gemini harness so the key is injected:

    python3 ~/workspace/custom-connectors/custom.gemini/bin/run_live.py \\
        ~/workspace/agent-rag-ingestion .venv/bin/python scripts/live_test.py

Checks, per question: the expected fact appears in the agent's answer, the
expected source + page is cited, and the near-miss unanswerable question
(asked about a quarter that does not exist yet) is refused rather than
answered with a neighbouring quarter's numbers.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_docs import (
    CORPUS_META,
    NEAR_MISS_UNANSWERABLE,
    QUESTIONS,
    make_corpus,
)

from agent_rag_ingestion import RagAgent, RagStore
from agent_rag_ingestion.embeddings import GeminiEmbedder


def main() -> int:
    started = time.time()
    results: list[dict] = []
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        corpus = make_corpus(Path(tmp) / "corpus")
        store = RagStore(
            Path(tmp) / "live.db", embedder=GeminiEmbedder(), strategy="per-page"
        )
        for name, meta in CORPUS_META.items():
            report = store.ingest(corpus / name, metadata=meta)
            print(f"ingest {name}: {report.summary()}")
        print(f"store stats: {store.stats()}")

        agent = RagAgent(store)
        for question, expected, source, page in QUESTIONS:
            answer = agent.ask(question)
            fact_ok = expected in answer.text
            cite_ok = any(
                source in c and str(page) in c for c in answer.citations
            ) or (source in answer.text and str(page) in answer.text)
            ok = fact_ok and cite_ok and not answer.refused
            failures += not ok
            results.append(
                {
                    "question": question,
                    "expected": expected,
                    "fact_ok": fact_ok,
                    "cite_ok": cite_ok,
                    "refused": answer.refused,
                    "answer": answer.text[:400],
                    "citations": answer.citations,
                    "pass": ok,
                }
            )
            print(f"[{'PASS' if ok else 'FAIL'}] {question}")
            print(f"       -> {answer.text.splitlines()[0][:160]}")

        answer = agent.ask(NEAR_MISS_UNANSWERABLE)
        ok = answer.refused or (
            "don't contain" in answer.text.lower()
            or "does not contain" in answer.text.lower()
            or "no information" in answer.text.lower()
        )
        failures += not ok
        results.append(
            {
                "question": NEAR_MISS_UNANSWERABLE,
                "expected": "refusal",
                "refused": answer.refused,
                "answer": answer.text[:400],
                "pass": ok,
            }
        )
        print(f"[{'PASS' if ok else 'FAIL'}] near-miss unanswerable refused")
        print(f"       -> {answer.text.splitlines()[0][:160]}")
        store.close()

    report = {
        "passed": failures == 0,
        "failures": failures,
        "elapsed_s": round(time.time() - started, 1),
        "results": results,
    }
    out_dir = Path(".runs/live")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("\nLIVE TEST PASSED" if failures == 0 else f"\nLIVE TEST FAILED ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
