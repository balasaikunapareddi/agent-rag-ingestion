"""Command line: create a store, ingest, search, ask.

    agent-rag-ingestion --db store.db ingest docs/ --doc-type report --year 2026
    agent-rag-ingestion --db store.db search "what was Q3 revenue"
    agent-rag-ingestion --db store.db ask "what was Q3 revenue"
    agent-rag-ingestion --db store.db stats
"""

from __future__ import annotations

import argparse
import json
import sys

from .agent import RagAgent
from .store import RagStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-rag-ingestion")
    parser.add_argument("--db", default="rag_store.db", help="store file")
    parser.add_argument("--chunk-tokens", type=int, default=300)
    parser.add_argument(
        "--strategy", default="token-window", choices=["token-window", "per-page"]
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ing = sub.add_parser("ingest", help="ingest a file or directory")
    p_ing.add_argument("source")
    p_ing.add_argument("--doc-type", default=None)
    p_ing.add_argument("--year", type=int, default=None)

    p_search = sub.add_parser("search", help="hybrid search with citations")
    p_search.add_argument("query")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--doc-type", default=None)
    p_search.add_argument("--year", type=int, default=None)
    p_search.add_argument("--semantic-weight", type=float, default=0.7)
    p_search.add_argument("--bm25-weight", type=float, default=0.3)
    p_search.add_argument("--rerank", action="store_true")

    p_ask = sub.add_parser("ask", help="ask the agent (needs an LLM key)")
    p_ask.add_argument("question")
    p_ask.add_argument("--top-k", type=int, default=5)
    p_ask.add_argument("--rerank", action="store_true")

    sub.add_parser("stats", help="store statistics")

    args = parser.parse_args(argv)
    store = RagStore(
        args.db, strategy=args.strategy, chunk_tokens=args.chunk_tokens
    )
    try:
        if args.cmd == "ingest":
            metadata = {}
            if args.doc_type:
                metadata["doc_type"] = args.doc_type
            if args.year:
                metadata["year"] = args.year
            report = store.ingest(args.source, metadata=metadata)
            print(report.summary())
            for name, err in report.failed.items():
                print(f"  FAILED {name}: {err}", file=sys.stderr)
            return 0 if not report.failed else 1
        if args.cmd == "search":
            filters = {}
            if args.doc_type:
                filters["doc_type"] = args.doc_type
            if args.year:
                filters["year"] = args.year
            hits = store.search(
                args.query,
                top_k=args.top_k,
                filters=filters or None,
                semantic_weight=args.semantic_weight,
                bm25_weight=args.bm25_weight,
                rerank=args.rerank,
            )
            print(json.dumps([h.as_dict() for h in hits], indent=2))
            return 0
        if args.cmd == "ask":
            agent = RagAgent(store, top_k=args.top_k, rerank=args.rerank)
            answer = agent.ask(args.question)
            print(answer.text)
            return 0
        if args.cmd == "stats":
            print(json.dumps(store.stats(), indent=2))
            print(json.dumps(store.list_documents(), indent=2))
            return 0
    finally:
        store.close()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
