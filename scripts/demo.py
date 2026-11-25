"""One-command demo: build a tiny fictional corpus, ingest it in one call
per file, ask scripted questions, print cited answers + pass/fail.

Runs fully offline (stub embedder + stub LLM) so anyone can try it without
a key. The live test (scripts/live_test.py) runs the same flow against real
Gemini embeddings and a real chat model.

    python scripts/demo.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_docs import CORPUS_META, QUESTIONS, UNANSWERABLE, make_corpus

from agent_rag_ingestion import RagAgent, RagStore, StubEmbedder, StubLLM


def main() -> int:
    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        corpus = make_corpus(Path(tmp) / "corpus")
        store = RagStore(
            Path(tmp) / "demo.db", embedder=StubEmbedder(), strategy="per-page"
        )
        print("== ingest ==")
        for name, meta in CORPUS_META.items():
            report = store.ingest(corpus / name, metadata=meta)
            print(f"  {name}: {report.summary()}")
        again = store.ingest(corpus / "northwind_q3_2026.pdf")
        status = "PASS" if again.skipped == ["northwind_q3_2026.pdf"] else "FAIL"
        failures += status == "FAIL"
        print(f"  [{status}] re-ingesting an unchanged file skips it")

        print("\n== ask ==")
        for question, expected, source, page in QUESTIONS:
            agent = RagAgent(store, llm=StubLLM())
            answer = agent.ask(question)
            cited = any(
                source in c and (f"p. {page}" in c or f"pp. " in c and str(page) in c)
                for c in answer.citations
            )
            ok = expected in answer.text and cited and not answer.refused
            failures += not ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {question}")
            print(f"        -> {' '.join(answer.text.split())[:150]}")

        agent = RagAgent(store, llm=StubLLM())
        answer = agent.ask(UNANSWERABLE)
        ok = answer.refused
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] unanswerable question is refused")
        print(f"        -> {answer.text}")
        store.close()

    print("\nDEMO PASSED" if failures == 0 else f"\nDEMO FAILED ({failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
