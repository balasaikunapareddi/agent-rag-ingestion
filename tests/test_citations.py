from pathlib import Path

import agent_rag_ingestion.video as video_module
from agent_rag_ingestion import RagStore, StubEmbedder
from agent_rag_ingestion.search import SearchHit
from agent_rag_ingestion.segmentation import TimedText


def test_page_citation_formats():
    single = SearchHit(text="x", source="a.pdf", score=1.0, semantic_score=1.0, bm25_score=0.0, start_page=2, end_page=2)
    assert single.citation == "a.pdf, p. 2"
    ranged = SearchHit(text="x", source="a.pdf", score=1.0, semantic_score=1.0, bm25_score=0.0, start_page=1, end_page=3)
    assert ranged.citation == "a.pdf, pp. 1–3"


def test_timestamp_citation_format():
    hit = SearchHit(
        text="x", source="talk.mp4", score=1.0, semantic_score=1.0, bm25_score=0.0,
        start_time=83.0, end_time=107.0,
    )
    assert hit.citation == "talk.mp4 @ 01:23–01:47"


def test_search_hit_citation_matches_segment_page(store: RagStore, corpus_dir: Path):
    store.ingest(corpus_dir / "acme_q3.pdf")
    hits = store.search("headcount end of Q3 employees", top_k=1)
    assert hits[0].citation == "acme_q3.pdf, p. 3"


def test_video_ingest_produces_timestamp_citations(tmp_path: Path, monkeypatch):
    fake = [
        TimedText(0.0, 6.0, "Welcome to the Acme earnings call."),
        TimedText(7.0, 14.0, "Revenue this quarter was nine million dollars."),
        TimedText(45.0, 52.0, "We close with guidance for next year."),
    ]
    monkeypatch.setattr(video_module, "transcribe", lambda path, model_size="tiny": fake)
    media = tmp_path / "call.mp4"
    media.write_bytes(b"fake-media-bytes")
    store = RagStore(tmp_path / "v.db", embedder=StubEmbedder(), window_seconds=30.0)
    report = store.ingest(media)
    assert report.added == ["call.mp4"]
    assert store.list_documents()[0]["kind"] == "video"
    hits = store.search("revenue quarter million", top_k=1)
    assert hits and hits[0].start_time == 0.0
    assert hits[0].citation.startswith("call.mp4 @ 00:00")
    store.close()
