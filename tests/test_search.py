from pathlib import Path

from agent_rag_ingestion import RagStore
from agent_rag_ingestion.search import SegmentRow, hybrid_search


def _ingested(store: RagStore, corpus_dir: Path) -> None:
    store.ingest(corpus_dir / "acme_q3.pdf", metadata={"doc_type": "report", "year": 2026})
    store.ingest(corpus_dir / "acme_q2.txt", metadata={"doc_type": "report", "year": 2026})
    store.ingest(corpus_dir / "helios.md", metadata={"doc_type": "report", "year": 2025})


def test_search_finds_fact_on_right_page(store: RagStore, corpus_dir: Path):
    _ingested(store, corpus_dir)
    hits = store.search("What was revenue in Q3?", top_k=3)
    assert hits
    assert hits[0].source == "acme_q3.pdf"
    assert hits[0].start_page == 2
    assert "4.2" in hits[0].text


def test_search_returns_both_signal_scores(store: RagStore, corpus_dir: Path):
    _ingested(store, corpus_dir)
    hit = store.search("headcount employees", top_k=1)[0]
    # Both signals must be alive on a matching query — an "or" here would
    # pass with one half of the hybrid search completely dead.
    assert hit.semantic_score > 0.0 and hit.bm25_score > 0.0
    assert 0.0 <= hit.score <= 1.0


def test_metadata_filter_restricts_results(store: RagStore, corpus_dir: Path):
    _ingested(store, corpus_dir)
    hits = store.search("capacity installed", top_k=5, filters={"year": 2025})
    assert hits and all(h.metadata.get("year") == 2025 for h in hits)
    assert hits[0].source == "helios.md"
    hits_2026 = store.search("capacity installed", top_k=5, filters={"year": 2026})
    assert all(h.source != "helios.md" for h in hits_2026)


def test_filter_matching_nothing_returns_empty(store: RagStore, corpus_dir: Path):
    _ingested(store, corpus_dir)
    assert store.search("revenue", filters={"year": 1999}) == []


def test_fusion_weights_change_ranking():
    # Row A is the semantic favourite (embedding aligned with the query) but
    # shares no words with it; row B is the BM25 favourite (full of the
    # query term) with an orthogonal embedding. The weights must decide.
    rows = [
        SegmentRow(1, "a.txt", "completely unrelated prose", 1, 1, None, None, {}, [1.0, 0.0]),
        SegmentRow(2, "b.txt", "revenue revenue revenue", 1, 1, None, None, {}, [0.0, 1.0]),
    ]
    query_vec = [1.0, 0.0]
    sem_first = hybrid_search(rows, "revenue", query_vec, semantic_weight=0.9, bm25_weight=0.1)
    assert sem_first[0].source == "a.txt"
    bm25_first = hybrid_search(rows, "revenue", query_vec, semantic_weight=0.1, bm25_weight=0.9)
    assert bm25_first[0].source == "b.txt"
