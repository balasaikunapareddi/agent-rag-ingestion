"""A tiny, deterministic tokenizer.

We deliberately do not depend on a model's real BPE tokenizer: chunk sizes in
this project are *configuration*, and the eval that compares chunk sizes needs
counts that are stable across machines and runs. This tokenizer approximates
BPE behaviour — words and punctuation are separate tokens — and is documented
as an approximation wherever it matters.
"""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*|[^\sA-Za-z0-9]")


def tokenize(text: str) -> list[str]:
    """Split text into approximate tokens (words and punctuation)."""
    return _TOKEN_RE.findall(text or "")


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """Like :func:`tokenize` but with (token, char_start, char_end) spans."""
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text or "")]


def count_tokens(text: str) -> int:
    return len(tokenize(text))
