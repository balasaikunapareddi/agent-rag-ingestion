from pathlib import Path

import docx

from agent_rag_ingestion.parsers import parse_document


def test_pdf_is_page_aware(corpus_dir: Path):
    doc = parse_document(corpus_dir / "acme_q3.pdf")
    assert doc.kind == "document"
    assert len(doc.pages) == 3
    assert [p.page_no for p in doc.pages] == [1, 2, 3]
    assert "4.2" in doc.pages[1].text
    assert "87" in doc.pages[2].text
    assert "4.2" not in doc.pages[0].text


def test_txt_and_md_are_single_page(corpus_dir: Path):
    txt = parse_document(corpus_dir / "acme_q2.txt")
    assert len(txt.pages) == 1 and "3.6" in txt.pages[0].text
    md = parse_document(corpus_dir / "helios.md")
    assert len(md.pages) == 1 and "240" in md.pages[0].text


def test_docx_parsing(tmp_path: Path):
    path = tmp_path / "memo.docx"
    d = docx.Document()
    d.add_paragraph("Quarterly memo.")
    d.add_paragraph("The budget for 2026 is $1.1 million.")
    d.save(str(path))
    doc = parse_document(path)
    assert len(doc.pages) == 1
    assert "1.1" in doc.pages[0].text


def test_unsupported_type_rejected(tmp_path: Path):
    path = tmp_path / "data.csv"
    path.write_text("a,b,c")
    try:
        parse_document(path)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
