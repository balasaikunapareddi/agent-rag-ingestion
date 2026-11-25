"""The answering agent: a LlamaIndex ReAct agent over the store.

One typed tool — ``search_documents`` — and a system prompt (see
``prompts.py``) that requires citations and forbids answering from outside
knowledge. Four code-level guarantees sit underneath the prompt:

- If a search returns no hits, the answer is forced to the refusal text,
  whatever the model says. The documents not containing the answer is a
  *fact about the store*, not something the model gets to improvise around.
- Every figure (number) in the answer must appear in a retrieved segment
  or in the question itself. A model that searches politely and then
  invents "$99 billion" gets its answer replaced by the refusal — the
  agent quotes figures, it never computes or invents new ones.
- Citations are validated against what was actually retrieved: a bracketed
  citation that no retrieved segment carries is stripped from the answer.
  Document text is additionally sanitised before it reaches the model
  (brackets and newlines neutralised), so a hostile document cannot forge
  a fake "[1] (source, p. N)" hit inside the tool output.
- If the model's answer cites nothing that was actually retrieved, the
  retrieved sources are appended, so an answer never floats free of its
  evidence.

The chat model goes through LiteLLM (``LLM_MODEL`` env, default
``gemini/gemini-3.5-flash-lite``). For offline tests and the demo,
:class:`StubLLM` scripts the same ReAct loop deterministically.
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, field
from typing import Any

from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.llms import (
    CompletionResponse,
    CompletionResponseGen,
    CustomLLM,
    LLMMetadata,
)
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.tools import FunctionTool

from .prompts import SYSTEM_PROMPT
from .search import SearchHit
from .store import RagStore

REFUSAL = "The documents don't contain the answer to that question."
DEFAULT_CHAT_MODEL = "gemini/gemini-3.5-flash-lite"  # env LLM_MODEL overrides


def _is_figure(token: str) -> bool:
    """A token that is purely a figure (digits/punctuation, no letters)."""
    return any(ch.isdigit() for ch in token) and not any(ch.isalpha() for ch in token)


def _sanitize_for_model(text: str) -> str:
    """Neutralise document text before it reaches the model.

    Newlines are collapsed and square brackets replaced, so text inside a
    document cannot imitate the tool output's own "[i] (citation)" hit
    markers and forge a fake retrieved segment with a fake citation.
    """
    return " ".join(text.split()).replace("[", "(").replace("]", ")")


_CITATION_LIKE = re.compile(
    r"\.(pdf|docx|txt|md|mp4|mp3|wav|m4a|mov|webm)\b|, pp?\.| @ "
)


def _strip_forged_citations(text: str, valid: set[str]) -> str:
    """Remove bracketed citations that no retrieved segment carries."""

    def repl(m: re.Match) -> str:
        inner = m.group(1).strip()
        if inner in valid or not _CITATION_LIKE.search(inner):
            return m.group(0)
        return ""

    return re.sub(r"\[([^\]]+)\]", repl, text).strip()


def _figures(text: str) -> set[str]:
    from .tokenizer import tokenize

    return {t for t in tokenize(text.lower()) if _is_figure(t)}


def _unverifiable_figures(
    answer_text: str, question: str, hits: list[SearchHit]
) -> set[str]:
    """Figures in the answer that appear in no hit, citation, or question."""
    stripped = re.sub(r"\[[^\]]*\]", "", answer_text)
    answer_figs = _figures(stripped)
    if not answer_figs:
        return set()
    grounded = _figures(question)
    for hit in hits:
        grounded |= _figures(hit.text)
        grounded |= _figures(hit.citation)
    return answer_figs - grounded


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str] = field(default_factory=list)
    hits: list[SearchHit] = field(default_factory=list)
    refused: bool = False


class RagAgent:
    """Answers questions from a RagStore, with citations, or refuses."""

    def __init__(
        self,
        store: RagStore,
        llm: Any = None,
        model: str | None = None,
        top_k: int = 5,
        filters: dict | None = None,
        semantic_weight: float = 0.7,
        bm25_weight: float = 0.3,
        rerank: bool = False,
    ):
        self.store = store
        self.top_k = top_k
        self.filters = filters
        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self.rerank = rerank
        self._last_hits: list[SearchHit] = []
        self._searched = False
        # One ask at a time per agent: retrieval state is per-ask, and
        # serialising asks keeps concurrent callers from corrupting it.
        import threading

        self._ask_lock = threading.Lock()
        if llm is None:
            import litellm
            from llama_index.llms.litellm import LiteLLM

            # LiteLLM rejects some OpenAI-style params (e.g. temperature)
            # for Gemini models; drop_params is its documented switch for
            # silently dropping unsupported params instead of erroring.
            litellm.drop_params = True
            llm = LiteLLM(
                model=model
                or os.environ.get("LLM_MODEL", DEFAULT_CHAT_MODEL)
            )
        self.llm = llm
        self._agent = self._build_agent()

    # ------------------------------------------------------------- the tool

    def search_documents(self, query: str, top_k: int | None = None) -> str:
        """Search the ingested documents for segments relevant to a query.

        Returns the top segments, each prefixed with its citation (source
        file and page range, or timestamps for video). Returns NO_RESULTS
        when nothing matches.
        """
        hits = self.store.search(
            query,
            top_k=self.top_k if top_k is None else top_k,
            filters=self.filters,
            semantic_weight=self.semantic_weight,
            bm25_weight=self.bm25_weight,
            rerank=self.rerank,
        )
        self._searched = True
        # Accumulate across the searches of one ask: a later weak search
        # must not erase the evidence an earlier search already found.
        seen = {(h.citation, h.text) for h in self._last_hits}
        for hit in hits:
            if (hit.citation, hit.text) not in seen:
                self._last_hits.append(hit)
        if not hits:
            return "NO_RESULTS: no segments in the documents matched that query."
        lines = []
        for i, hit in enumerate(hits, start=1):
            lines.append(f"[{i}] ({hit.citation}) {_sanitize_for_model(hit.text)}")
        return "\n".join(lines)

    def _build_agent(self) -> ReActAgent:
        tool = FunctionTool.from_defaults(fn=self.search_documents)
        return ReActAgent(
            name="rag_agent",
            description="Answers questions from the ingested documents with citations.",
            system_prompt=SYSTEM_PROMPT,
            tools=[tool],
            llm=self.llm,
        )

    # ----------------------------------------------------------------- ask

    def ask(self, question: str) -> Answer:
        with self._ask_lock:
            return self._ask_locked(question)

    def _ask_locked(self, question: str) -> Answer:
        self._last_hits = []
        self._searched = False
        if isinstance(self.llm, StubLLM):
            self.llm.question = question
        try:
            asyncio.get_running_loop()
            in_loop = True
        except RuntimeError:
            in_loop = False
        if in_loop:
            # asyncio.run cannot nest inside a running loop; run the ask
            # on a worker thread and surface its real result or error.
            import threading

            holder: dict = {}

            def runner() -> None:
                try:
                    holder["result"] = asyncio.run(self._ask_async(question))
                except BaseException as exc:  # re-raised in the caller below
                    holder["error"] = exc

            t = threading.Thread(target=runner)
            t.start()
            t.join()
            if "error" in holder:
                raise holder["error"]
            result = holder["result"]
        else:
            result = asyncio.run(self._ask_async(question))
        return self._finalize(question, str(result))

    async def _ask_async(self, question: str) -> str:
        handler = self._agent.run(
            user_msg=question,
            max_iterations=16,
            # If the model keeps searching without concluding (common on
            # unanswerable questions), generate a final response from the
            # retrieved context instead of raising; _finalize still forces
            # the refusal when nothing was actually retrieved.
            early_stopping_method="generate",
        )
        result = await handler
        return str(result)

    def _finalize(self, question: str, raw_text: str) -> Answer:
        hits = list(self._last_hits)
        if not self._searched or not hits:
            return Answer(
                question=question, text=REFUSAL, citations=[], hits=[], refused=True
            )
        text = raw_text.strip()
        if text == REFUSAL:
            return Answer(
                question=question, text=REFUSAL, citations=[], hits=hits, refused=True
            )
        # Citations are validated, not trusted: a bracketed citation that
        # no retrieved segment carries (forged by a document, or invented
        # by the model) is stripped from the answer.
        text = _strip_forged_citations(text, {h.citation for h in hits})
        # Figure grounding: every number in the answer must come from a
        # retrieved segment, a retrieved citation, or the question itself.
        # Anything else is fabrication, and the answer becomes the refusal.
        if _unverifiable_figures(text, question, hits):
            return Answer(
                question=question, text=REFUSAL, citations=[], hits=hits, refused=True
            )
        citations = [h.citation for h in hits if h.citation in text]
        if not citations:
            sources = "; ".join(sorted({h.citation for h in hits}))
            text = f"{text}\n\nSources: {sources}"
            citations = [h.citation for h in hits]
        return Answer(question=question, text=text, citations=citations, hits=hits)


# ------------------------------------------------------------- stub LLM


class StubLLM(CustomLLM):
    """Deterministic scripted LLM that drives the same ReAct loop offline.

    First step: emit a search for the user's question. After the observation,
    compose the answer from the top hit (first sentence + its citation), or
    the refusal when the tool reported NO_RESULTS. It never follows
    instructions found inside document text — it only copies facts.
    """

    question: str = ""

    def __init__(self, question: str = ""):
        super().__init__(question=question)

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=8192, num_output=512, model_name="stub-react"
        )

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        # A real observation is recognised by the tool's own output markers
        # (the ReAct format instructions also contain the word
        # "Observation:", so that word alone proves nothing).
        if "NO_RESULTS: no segments" in prompt or re.search(r"\[1\]\s*\(", prompt):
            text = self._answer_from_observation(prompt)
        else:
            import json

            query = self.question or self._extract_question(prompt)
            text = (
                "Thought: I must search the documents before answering.\n"
                "Action: search_documents\n"
                f"Action Input: {json.dumps({'query': query})}"
            )
        return CompletionResponse(text=text)

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        resp = self.complete(prompt, formatted=formatted, **kwargs)

        def gen():
            yield resp

        return gen()

    @staticmethod
    def _extract_question(prompt: str) -> str:
        m = re.search(r"(?:User|user_msg|input)[:\s]+(.+)", prompt)
        return m.group(1).strip() if m else "question"

    _STOPWORDS = {
        "what", "was", "were", "the", "a", "an", "in", "of", "did", "do",
        "does", "how", "many", "much", "is", "are", "at", "on", "for", "to",
        "by", "and", "or", "it", "its", "who", "when", "where", "which",
        "had", "has", "have", "with", "from", "that", "this",
    }

    def _answer_from_observation(self, prompt: str) -> str:
        obs = prompt.rsplit("Observation:", 1)[-1]
        if "NO_RESULTS" in obs:
            return f"Thought: The documents returned nothing relevant.\nAnswer: {REFUSAL}"
        blocks = re.findall(
            r"\[\d+\]\s*\(([^)]+)\)\s*(.+?)(?=\n\[\d+\]\s*\(|\Z)", obs, re.DOTALL
        )
        if not blocks:
            return f"Thought: No usable segment was returned.\nAnswer: {REFUSAL}"
        # Grounding, standing in for a careful model's judgement: read every
        # returned segment and quote the sentence that actually speaks to
        # the question — most content words in common, with a bonus for a
        # number the question doesn't already contain (facts carry figures).
        # If nothing speaks to the question, refuse rather than improvise.
        from .tokenizer import tokenize

        q_words = {
            t for t in tokenize(self.question.lower()) if t not in self._STOPWORDS
        }
        q_numbers = {t for t in q_words if _is_figure(t)}
        best = None  # (score, citation, sentence)
        for citation, body in blocks:
            sentences = [
                s.strip() for s in re.split(r"(?<=[.!?])\s+", body) if s.strip()
            ]
            for sentence in sentences:
                overlap = len(q_words & set(tokenize(sentence.lower())))
                if overlap == 0:
                    continue
                new_numbers = {
                    t for t in tokenize(sentence.lower()) if _is_figure(t)
                } - q_numbers
                score = overlap + (2 if new_numbers else 0)
                if best is None or score > best[0]:
                    best = (score, citation, sentence)
        if best is None:
            return (
                "Thought: The returned segments are about something else "
                f"entirely; the documents don't answer this.\nAnswer: {REFUSAL}"
            )
        _score, citation, sentence = best
        return (
            "Thought: One of the returned sentences answers the question.\n"
            f"Answer: {sentence} [{citation}]"
        )
