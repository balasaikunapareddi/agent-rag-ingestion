from agent_rag_ingestion.parsers import Page, ParsedDocument
from agent_rag_ingestion.segmentation import (
    TimedText,
    segment_document,
    window_timed_segments,
)


def _doc(page_token_counts: list[int]) -> ParsedDocument:
    pages = []
    for i, n in enumerate(page_token_counts, start=1):
        text = " ".join(f"w{i}x{j}" for j in range(n))
        pages.append(Page(i, text))
    return ParsedDocument(name="t.txt", kind="document", pages=pages)


def test_token_window_respects_chunk_size_and_records_pages():
    doc = _doc([100, 100])
    segments = segment_document(doc, strategy="token-window", chunk_tokens=60, overlap_tokens=0)
    assert len(segments) >= 4
    assert all(s.token_count <= 60 for s in segments)
    # A window must span the page boundary and record it honestly.
    assert any(s.start_page == 1 and s.end_page == 2 for s in segments)
    assert segments[0].start_page == 1 and segments[0].end_page == 1
    assert segments[-1].end_page == 2


def test_token_window_overlap():
    doc = _doc([100])
    no_overlap = segment_document(doc, strategy="token-window", chunk_tokens=50, overlap_tokens=0)
    with_overlap = segment_document(doc, strategy="token-window", chunk_tokens=50, overlap_tokens=20)
    assert len(with_overlap) > len(no_overlap)
    # The overlap must be real repeated text, not just more segments: the
    # first two overlapped segments share the 20 overlap tokens.
    from agent_rag_ingestion.tokenizer import tokenize

    shared = set(tokenize(with_overlap[0].text)) & set(tokenize(with_overlap[1].text))
    assert len(shared) >= 20


def test_per_page_one_segment_per_page():
    doc = _doc([30, 45, 10])
    segments = segment_document(doc, strategy="per-page", chunk_tokens=300)
    assert len(segments) == 3
    assert [(s.start_page, s.end_page) for s in segments] == [(1, 1), (2, 2), (3, 3)]


def test_per_page_splits_long_pages():
    doc = _doc([250])
    segments = segment_document(doc, strategy="per-page", chunk_tokens=100)
    assert len(segments) == 3
    assert all(s.start_page == 1 and s.end_page == 1 for s in segments)
    assert all(s.token_count <= 100 for s in segments)


def test_window_text_preserves_punctuation():
    doc = ParsedDocument(
        name="t.txt",
        kind="document",
        pages=[Page(1, "Revenue was $4.2 million, up 18% year on year.")],
    )
    segments = segment_document(doc, strategy="token-window", chunk_tokens=300)
    assert "$4.2 million, up 18%" in segments[0].text


def test_timed_windows_group_utterances():
    timed = [
        TimedText(0.0, 5.0, "Hello and welcome."),
        TimedText(6.0, 12.0, "Today we discuss revenue."),
        TimedText(40.0, 46.0, "Revenue grew strongly."),
        TimedText(47.0, 52.0, "Costs fell."),
    ]
    segments = window_timed_segments(timed, window_seconds=30.0)
    assert len(segments) == 2
    assert segments[0].start_time == 0.0 and segments[0].end_time == 12.0
    assert "welcome" in segments[0].text
    assert segments[1].start_time == 40.0 and segments[1].end_time == 52.0


def test_empty_document_yields_no_segments():
    doc = ParsedDocument(name="t.txt", kind="document", pages=[Page(1, "   ")])
    assert segment_document(doc) == []
