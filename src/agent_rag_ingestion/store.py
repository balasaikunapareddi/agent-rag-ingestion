"""The data store: a local "backing collection" in a single SQLite file.

This mirrors Google's shape — create a store, ingest in one call, search in
one call — without any external vector database:

- :meth:`RagStore.ingest` parses, segments, embeds and stores a file or a
  whole directory. Re-ingesting an unchanged file skips it (content hash);
  a changed file replaces its old segments, never duplicates them.
- :meth:`RagStore.search` runs hybrid semantic + BM25 search and returns
  segments with page-range (or timestamp) citations.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .embeddings import Embedder, default_embedder
from .parsers import (
    SUPPORTED_DOC_EXTS,
    SUPPORTED_MEDIA_EXTS,
    bytes_sha256,
    parse_document_bytes,
)
from .search import SearchHit, SegmentRow, hybrid_search
from .segmentation import segment_document, window_timed_segments

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    kind TEXT NOT NULL,
    metadata TEXT NOT NULL DEFAULT '{}',
    page_count INTEGER NOT NULL DEFAULT 0,
    ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    start_page INTEGER,
    end_page INTEGER,
    start_time REAL,
    end_time REAL,
    token_count INTEGER NOT NULL DEFAULT 0,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_segments_doc ON segments(doc_id);
"""


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    segments_added: int = 0

    def summary(self) -> str:
        return (
            f"added={len(self.added)} updated={len(self.updated)} "
            f"skipped={len(self.skipped)} failed={len(self.failed)} "
            f"segments={self.segments_added}"
        )


class RagStore:
    """One data store backed by one SQLite file, created automatically."""

    def __init__(
        self,
        path: str | Path = "rag_store.db",
        embedder: Embedder | None = None,
        strategy: str = "token-window",
        chunk_tokens: int = 300,
        overlap_tokens: int = 40,
        window_seconds: float = 30.0,
    ):
        if chunk_tokens < 1:
            raise ValueError(f"chunk_tokens must be >= 1, got {chunk_tokens}")
        if not 0 <= overlap_tokens < chunk_tokens:
            raise ValueError(
                "overlap_tokens must satisfy 0 <= overlap < chunk_tokens, "
                f"got overlap={overlap_tokens}, chunk={chunk_tokens}"
            )
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be > 0, got {window_seconds}")
        self.db_path = Path(path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or default_embedder()
        self.strategy = strategy
        self.chunk_tokens = chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.window_seconds = window_seconds
        # check_same_thread=False + a lock: agent frameworks call tools
        # from worker threads, and the store must survive that.
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._lock = threading.RLock()
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------ API

    def ingest(
        self, source: str | Path, metadata: dict | None = None
    ) -> IngestReport:
        """One call: parse → segment → embed → store, for a file or directory."""
        src = Path(source).expanduser()
        report = IngestReport()
        files = self._collect_files(src)
        with self._lock:
            for file_path, display_name in files:
                # One transaction per file: a failure mid-file rolls back
                # that file only, so a failed re-ingest can never destroy
                # the previously stored version.
                try:
                    self._ingest_file(file_path, display_name, metadata or {}, report)
                    self._conn.commit()
                except Exception as exc:  # one bad file must not sink the batch
                    self._conn.rollback()
                    report.failed[file_path.name] = f"{type(exc).__name__}: {exc}"
        return report

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict | None = None,
        semantic_weight: float = 0.7,
        bm25_weight: float = 0.3,
        rerank: bool = False,
        reranker=None,
    ) -> list[SearchHit]:
        """One call: hybrid search returning cited segments."""
        with self._lock:
            rows = self._load_rows(filters)
        if not rows:
            return []
        query_embedding = self.embedder.embed([query])[0]
        hits = hybrid_search(
            rows,
            query,
            query_embedding,
            top_k=top_k if not rerank else max(top_k * 3, top_k),
            semantic_weight=semantic_weight,
            bm25_weight=bm25_weight,
        )
        if rerank and hits:
            from .rerank import LLMReranker

            reranker = reranker or LLMReranker()
            hits = reranker.rerank(query, hits, top_k)
        return hits[:top_k]

    def stats(self) -> dict:
        with self._lock:
            cur = self._conn.cursor()
            docs = cur.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            segs = cur.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        return {
            "documents": docs,
            "segments": segs,
            "embedder": getattr(self.embedder, "name", "unknown"),
            "strategy": self.strategy,
            "chunk_tokens": self.chunk_tokens,
            "db_path": str(self.db_path),
        }

    def list_documents(self) -> list[dict]:
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                "SELECT name, kind, metadata, page_count FROM documents ORDER BY name"
            ).fetchall()
        out = []
        for row in rows:
            out.append(
                {
                    "name": row[0],
                    "kind": row[1],
                    "metadata": json.loads(row[2]),
                    "page_count": row[3],
                }
            )
        return out

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------- internal

    def _collect_files(self, src: Path) -> list[tuple[Path, str]]:
        """Files to ingest, each with its citation display name.

        The display name is the path relative to the ingested directory
        (just the file name for a single-file ingest), so two files with
        the same name in different subfolders cite unambiguously.
        Symlinks inside a directory are not followed: a directory ingest
        must not pull in content from outside the tree it was pointed at.
        A directly named file is always honoured, symlink or not — the
        caller pointed at it explicitly.
        """
        if src.is_file():
            return [(src, src.name)]
        if src.is_dir():
            exts = SUPPORTED_DOC_EXTS | SUPPORTED_MEDIA_EXTS
            return sorted(
                (p, str(p.relative_to(src)))
                for p in src.rglob("*")
                if p.is_file()
                and not p.is_symlink()
                and p.suffix.lower() in exts
            )
        raise FileNotFoundError(f"No such file or directory: {src}")

    def _ingest_file(
        self, path: Path, display_name: str, metadata: dict, report: IngestReport
    ) -> None:
        # Read the bytes once: the stored hash covers exactly the bytes
        # that get parsed, so a file changing mid-ingest cannot leave the
        # store holding segments that don't match their recorded hash.
        data = path.read_bytes()
        digest = bytes_sha256(data)
        key = str(path.resolve())
        cur = self._conn.cursor()
        existing = cur.execute(
            "SELECT id, sha256, metadata FROM documents WHERE path = ?", (key,)
        ).fetchone()
        if existing and existing[1] == digest:
            # Unchanged content: skip — but metadata passed this time is
            # not silently dropped; a changed metadata dict is applied.
            if metadata and json.loads(existing[2]) != metadata:
                cur.execute(
                    "UPDATE documents SET metadata = ? WHERE id = ?",
                    (json.dumps(metadata), existing[0]),
                )
            report.skipped.append(path.name)
            return

        ext = path.suffix.lower()
        if ext in SUPPORTED_MEDIA_EXTS:
            segments, kind, page_count = self._prepare_media(path)
        else:
            doc = parse_document_bytes(path.name, data)
            segments = segment_document(
                doc,
                strategy=self.strategy,
                chunk_tokens=self.chunk_tokens,
                overlap_tokens=self.overlap_tokens,
            )
            kind, page_count = doc.kind, len(doc.pages)

        embeddings = (
            self.embedder.embed([s.text for s in segments]) if segments else []
        )
        # A short or ragged embedder response must fail loudly here, not
        # silently store a prefix of the segments (or garbage vectors).
        if len(embeddings) != len(segments):
            raise ValueError(
                f"embedder returned {len(embeddings)} vectors for "
                f"{len(segments)} segments"
            )
        dims = {len(e) for e in embeddings if e is not None}
        if len(dims) > 1:
            raise ValueError(
                f"embedder returned inconsistent dimensions: {sorted(dims)}"
            )

        if existing:
            cur.execute("DELETE FROM segments WHERE doc_id = ?", (existing[0],))
            cur.execute("DELETE FROM documents WHERE id = ?", (existing[0],))
            report.updated.append(path.name)
        else:
            report.added.append(path.name)

        cur.execute(
            "INSERT INTO documents (path, name, sha256, kind, metadata, page_count, ingested_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                display_name,
                digest,
                kind,
                json.dumps(metadata),
                page_count,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        doc_id = cur.lastrowid
        inserted = 0
        for idx, (seg, emb) in enumerate(zip(segments, embeddings)):
            blob = (
                np.asarray(emb, dtype=np.float32).tobytes() if emb is not None else None
            )
            cur.execute(
                "INSERT INTO segments (doc_id, idx, text, start_page, end_page,"
                " start_time, end_time, token_count, embedding)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id,
                    idx,
                    seg.text,
                    seg.start_page,
                    seg.end_page,
                    seg.start_time,
                    seg.end_time,
                    seg.token_count,
                    blob,
                ),
            )
            inserted += 1
        report.segments_added += inserted

    def _prepare_media(self, path: Path):
        from .video import transcribe

        timed = transcribe(path)
        segments = window_timed_segments(timed, window_seconds=self.window_seconds)
        return segments, "video", 0

    def _load_rows(self, filters: dict | None) -> list[SegmentRow]:
        cur = self._conn.cursor()
        rows: list[SegmentRow] = []
        for row in cur.execute(
            "SELECT s.id, d.name, s.text, s.start_page, s.end_page, s.start_time,"
            " s.end_time, d.metadata, s.embedding"
            " FROM segments s JOIN documents d ON d.id = s.doc_id"
        ):
            metadata = json.loads(row[7])
            if filters and any(metadata.get(k) != v for k, v in filters.items()):
                continue
            embedding = None
            if row[8]:
                embedding = np.frombuffer(row[8], dtype=np.float32).tolist()
            rows.append(
                SegmentRow(
                    segment_id=row[0],
                    doc_name=row[1],
                    text=row[2],
                    start_page=row[3],
                    end_page=row[4],
                    start_time=row[5],
                    end_time=row[6],
                    metadata=metadata,
                    embedding=embedding,
                )
            )
        return rows
