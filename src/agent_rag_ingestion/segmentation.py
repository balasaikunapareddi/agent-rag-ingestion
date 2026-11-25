"""Segmentation: split a parsed document into retrievable segments.

Two strategies, both configurable — this is one of the knobs Google's managed
service hides:

- ``token-window``: sliding windows of ``chunk_tokens`` approximate tokens
  with ``overlap_tokens`` of overlap. A window never crosses a page boundary
  without recording it: every segment stores the exact start/end page it
  spans, which is what makes page-range citations possible.
- ``per-page``: one segment per page (pages longer than ``chunk_tokens`` are
  still split, with the split recorded in the page range).

Video transcripts are segmented by fixed time windows instead
(:func:`window_timed_segments`), so citations come out as timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass

from .parsers import ParsedDocument
from .tokenizer import count_tokens, token_spans


@dataclass
class Segment:
    text: str
    start_page: int | None = None
    end_page: int | None = None
    start_time: float | None = None  # seconds, video only
    end_time: float | None = None

    @property
    def token_count(self) -> int:
        return count_tokens(self.text)


@dataclass
class TimedText:
    """One transcribed utterance with its time span (seconds)."""

    start: float
    end: float
    text: str


def segment_document(
    doc: ParsedDocument,
    strategy: str = "token-window",
    chunk_tokens: int = 300,
    overlap_tokens: int = 40,
) -> list[Segment]:
    if strategy == "per-page":
        return _segment_per_page(doc, chunk_tokens)
    if strategy == "token-window":
        return _segment_token_window(doc, chunk_tokens, overlap_tokens)
    raise ValueError(f"Unknown segmentation strategy: {strategy!r}")


def _segment_token_window(
    doc: ParsedDocument, chunk_tokens: int, overlap_tokens: int
) -> list[Segment]:
    # Flatten the document into (token, page_no, char_start, char_end) so a
    # window can record exactly which pages it spans — and so its text can
    # be sliced from the original pages, preserving real punctuation.
    flat: list[tuple[str, int, int, int]] = []
    page_texts: dict[int, str] = {}
    for page in doc.pages:
        page_texts[page.page_no] = page.text
        for tok, start, end in token_spans(page.text):
            flat.append((tok, page.page_no, start, end))
    if not flat:
        return []
    segments: list[Segment] = []
    step = max(1, chunk_tokens - overlap_tokens)
    start = 0
    while start < len(flat):
        window = flat[start : start + chunk_tokens]
        segments.append(
            Segment(
                text=_window_text(window, page_texts),
                start_page=window[0][1],
                end_page=window[-1][1],
            )
        )
        if start + chunk_tokens >= len(flat):
            break
        start += step
    return segments


def _window_text(
    window: list[tuple[str, int, int, int]], page_texts: dict[int, str]
) -> str:
    parts: list[str] = []
    current_page = None
    span_start = span_end = 0
    for _tok, page_no, start, end in window:
        if page_no != current_page:
            if current_page is not None:
                parts.append(page_texts[current_page][span_start:span_end])
            current_page, span_start = page_no, start
        span_end = end
    if current_page is not None:
        parts.append(page_texts[current_page][span_start:span_end])
    return "\n".join(parts).strip()


def _segment_per_page(doc: ParsedDocument, chunk_tokens: int) -> list[Segment]:
    segments: list[Segment] = []
    for page in doc.pages:
        spans = token_spans(page.text)
        if not spans:
            continue
        if len(spans) <= chunk_tokens:
            segments.append(
                Segment(text=page.text.strip(), start_page=page.page_no, end_page=page.page_no)
            )
        else:
            for i in range(0, len(spans), chunk_tokens):
                part = spans[i : i + chunk_tokens]
                segments.append(
                    Segment(
                        text=page.text[part[0][1] : part[-1][2]].strip(),
                        start_page=page.page_no,
                        end_page=page.page_no,
                    )
                )
    return segments


def _split_long_utterance(item: TimedText, window_seconds: float) -> list[TimedText]:
    """Split an utterance longer than the window into window-sized pieces.

    Whisper usually emits short utterances, but a long monologue can arrive
    as one 100-second block; without splitting, its "window" would be the
    whole block and the timestamp citation uselessly wide. Words are
    distributed across the pieces and times interpolated.
    """
    duration = item.end - item.start
    words = item.text.split()
    if duration <= window_seconds or len(words) < 2:
        return [item]
    import math

    n = min(math.ceil(duration / window_seconds), len(words))
    if n <= 1:
        return [item]
    per = math.ceil(len(words) / n)
    pieces: list[TimedText] = []
    for i in range(n):
        part = words[i * per : (i + 1) * per]
        if not part:
            break
        pieces.append(
            TimedText(
                start=item.start + duration * i / n,
                end=item.start + duration * (i + 1) / n,
                text=" ".join(part),
            )
        )
    return pieces


def window_timed_segments(
    timed: list[TimedText], window_seconds: float = 30.0
) -> list[Segment]:
    """Group transcript utterances into fixed time windows for citation."""
    if not timed:
        return []
    timed = [p for item in timed for p in _split_long_utterance(item, window_seconds)]
    segments: list[Segment] = []
    bucket: list[TimedText] = []
    bucket_start = timed[0].start

    def flush(items: list[TimedText]) -> None:
        if items:
            segments.append(
                Segment(
                    text=" ".join(t.text.strip() for t in items if t.text.strip()),
                    start_time=items[0].start,
                    end_time=items[-1].end,
                )
            )

    for item in timed:
        # A new window starts when this utterance would end beyond the
        # current window — so a segment never spans much more than
        # window_seconds, and its timestamp citation stays tight.
        if bucket and item.end - bucket_start > window_seconds:
            flush(bucket)
            bucket = []
            bucket_start = item.start
        bucket.append(item)
    flush(bucket)
    return segments
