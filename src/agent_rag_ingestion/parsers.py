"""File parsers: turn a file on disk into page-aware text.

Every parser returns a :class:`ParsedDocument` whose text is split into
*pages* (1-based). PDFs are genuinely page-aware. DOCX/TXT/MD have no fixed
pagination, so the whole file is page 1 — citations for those formats point
at the file, which is the honest thing to do.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_DOC_EXTS = {".pdf", ".docx", ".txt", ".md"}
SUPPORTED_MEDIA_EXTS = {".mp4", ".mp3", ".wav", ".m4a", ".mov", ".webm"}


@dataclass
class Page:
    page_no: int  # 1-based
    text: str


@dataclass
class ParsedDocument:
    name: str
    kind: str  # "document" | "video"
    pages: list[Page] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_document(path: Path) -> ParsedDocument:
    return parse_document_bytes(path.name, path.read_bytes())


def parse_document_bytes(name: str, data: bytes) -> ParsedDocument:
    """Parse from bytes, so the stored hash covers exactly what was parsed."""
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf_bytes(name, data)
    if ext == ".docx":
        return _parse_docx_bytes(name, data)
    if ext in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace")
        return ParsedDocument(name=name, kind="document", pages=[Page(1, text)])
    raise ValueError(f"Unsupported document type: {ext} ({name})")


def _parse_pdf_bytes(name: str, data: bytes) -> ParsedDocument:
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        pages.append(Page(i, page.extract_text() or ""))
    return ParsedDocument(name=name, kind="document", pages=pages)


def _parse_docx_bytes(name: str, data: bytes) -> ParsedDocument:
    import io

    import docx

    doc = docx.Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return ParsedDocument(
        name=name, kind="document", pages=[Page(1, "\n".join(parts))]
    )
