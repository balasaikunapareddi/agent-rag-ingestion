"""agent-rag-ingestion: one-call RAG ingestion and cited search, locally.

The public surface mirrors Google's Agent Retrieval shape:

>>> store = RagStore("my_store.db")
>>> store.ingest("docs/")            # parse → segment → embed → store
>>> hits = store.search("revenue?")  # hybrid search, cited segments
>>> agent = RagAgent(store)
>>> answer = agent.ask("What was Q3 revenue?")
"""

from .agent import Answer, RagAgent, StubLLM
from .embeddings import GeminiEmbedder, StubEmbedder
from .search import SearchHit
from .store import IngestReport, RagStore

__all__ = [
    "Answer",
    "GeminiEmbedder",
    "IngestReport",
    "RagAgent",
    "RagStore",
    "SearchHit",
    "StubEmbedder",
    "StubLLM",
]

__version__ = "0.1.0"
