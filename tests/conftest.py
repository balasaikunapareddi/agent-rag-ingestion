import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent_rag_ingestion import RagStore, StubEmbedder  # noqa: E402


def write_pdf(path: Path, pages: list[str]) -> None:
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=LETTER)
    for text in pages:
        y = 720
        for line in text.split("\n"):
            c.drawString(56, y, line)
            y -= 15
        c.showPage()
    c.save()


@pytest.fixture()
def corpus_dir(tmp_path: Path) -> Path:
    d = tmp_path / "corpus"
    d.mkdir()
    write_pdf(
        d / "acme_q3.pdf",
        [
            "Acme Corp Q3 investor update. Acme makes anvils and rockets.",
            "Revenue for Q3 was $4.2 million. Gross margin reached 41 percent.",
            "Headcount at the end of Q3 was 87 employees.",
        ],
    )
    (d / "acme_q2.txt").write_text(
        "Acme Corp Q2 summary. Revenue for Q2 was $3.6 million.", encoding="utf-8"
    )
    (d / "helios.md").write_text(
        "# Helios Solar\n\nHelios installed 240 megawatts of capacity in 2025.",
        encoding="utf-8",
    )
    return d


@pytest.fixture()
def store(tmp_path: Path) -> RagStore:
    s = RagStore(tmp_path / "test.db", embedder=StubEmbedder(), strategy="per-page")
    yield s
    s.close()
