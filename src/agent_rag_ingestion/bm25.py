"""A small pure-Python BM25 index — the full-text half of hybrid search.

No external dependency, deterministic, and rebuilt in memory from the stored
segments at search time. At the scale this project targets (a team's document
set, thousands of segments) that is fast enough and keeps the store a single
SQLite file.
"""

from __future__ import annotations

import math
from collections import Counter

from .tokenizer import tokenize


class BM25Index:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = [tokenize(d.lower()) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.n = len(documents)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.term_freqs: list[Counter] = [Counter(t) for t in self.doc_tokens]
        df: Counter = Counter()
        for tf in self.term_freqs:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log(1 + (self.n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def scores(self, query: str) -> list[float]:
        if self.n == 0:
            return []
        q_terms = tokenize(query.lower())
        out: list[float] = []
        for i in range(self.n):
            tf = self.term_freqs[i]
            dl = self.doc_len[i] or 1
            score = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                score += idf * (freq * (self.k1 + 1)) / denom
            out.append(score)
        return out
