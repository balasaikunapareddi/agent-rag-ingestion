from pathlib import Path

from agent_rag_ingestion import RagStore, StubEmbedder


def test_ingest_adds_documents_and_segments(store: RagStore, corpus_dir: Path):
    report = store.ingest(corpus_dir / "acme_q3.pdf", metadata={"doc_type": "report", "year": 2026})
    assert report.added == ["acme_q3.pdf"]
    assert report.segments_added == 3
    stats = store.stats()
    assert stats["documents"] == 1 and stats["segments"] == 3


def test_reingest_unchanged_skips(store: RagStore, corpus_dir: Path):
    store.ingest(corpus_dir / "acme_q3.pdf")
    report = store.ingest(corpus_dir / "acme_q3.pdf")
    assert report.skipped == ["acme_q3.pdf"]
    assert report.segments_added == 0
    assert store.stats()["segments"] == 3


def test_reingest_changed_updates_without_duplicating(store: RagStore, tmp_path: Path):
    f = tmp_path / "notes.txt"
    f.write_text("The launch date is March 3.", encoding="utf-8")
    store.ingest(f)
    f.write_text("The launch date is April 17.", encoding="utf-8")
    report = store.ingest(f)
    assert report.updated == ["notes.txt"]
    assert store.stats()["documents"] == 1
    assert store.stats()["segments"] == 1
    hits = store.search("launch date", top_k=1)
    assert "April 17" in hits[0].text
    assert "March 3" not in hits[0].text


def test_directory_ingest_ignores_unsupported(store: RagStore, corpus_dir: Path):
    (corpus_dir / "picture.png").write_bytes(b"\x89PNG")
    report = store.ingest(corpus_dir)
    assert sorted(report.added) == ["acme_q2.txt", "acme_q3.pdf", "helios.md"]
    assert report.failed == {}


def test_metadata_is_stored(store: RagStore, corpus_dir: Path):
    store.ingest(corpus_dir / "helios.md", metadata={"doc_type": "report", "year": 2025})
    docs = store.list_documents()
    assert docs[0]["metadata"] == {"doc_type": "report", "year": 2025}


def test_missing_path_raises(store: RagStore, tmp_path: Path):
    try:
        store.ingest(tmp_path / "nope")
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_store_created_automatically(tmp_path: Path):
    db = tmp_path / "nested" / "auto.db"
    s = RagStore(db, embedder=StubEmbedder())
    assert db.exists()
    s.close()
