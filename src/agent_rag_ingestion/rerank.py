"""Optional LLM reranking — the third knob, off by default.

Hybrid fusion gets you a good candidate list cheaply. Reranking spends one
LLM call to re-score the top candidates against the question. Google's
service offers this as a toggle too; here the toggle, the model, and the
prompt are all visible.
"""

from __future__ import annotations

import os
import re

from .prompts import RERANK_PROMPT
from .search import SearchHit

DEFAULT_CHAT_MODEL = "gemini/gemini-3.5-flash-lite"  # env LLM_MODEL overrides


class LLMReranker:
    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_CHAT_MODEL)

    def rerank(
        self, query: str, hits: list[SearchHit], top_k: int
    ) -> list[SearchHit]:
        import litellm

        litellm.drop_params = True  # Gemini rejects some params; see agent.py
        listing = "\n\n".join(
            f"{i + 1}: {hit.text[:600]}" for i, hit in enumerate(hits)
        )
        resp = litellm.completion(
            model=self.model,
            messages=[
                {"role": "system", "content": RERANK_PROMPT},
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nSegments:\n{listing}",
                },
            ],
        )
        scores = self._parse_scores(resp.choices[0].message.content or "", len(hits))
        ranked = sorted(
            zip(hits, scores), key=lambda pair: pair[1], reverse=True
        )
        return [hit for hit, _ in ranked[:top_k]]

    @staticmethod
    def _parse_scores(text: str, n: int) -> list[float]:
        scores = [0.0] * n
        for line in text.splitlines():
            m = re.match(r"\s*(\d+)\s*[:\-]\s*(\d+(?:\.\d+)?)", line)
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < n:
                    scores[idx] = float(m.group(2))
        return scores
