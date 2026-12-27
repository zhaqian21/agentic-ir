"""Optional, independently switchable fast path for the pinned SIEVE-BM25 adapter."""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass


@dataclass
class Explanations:
    skipped: int = 0

    def omit(self, searcher, query, doc):
        self.skipped += 1
        return ()


@contextmanager
def scores_only(workspace):
    """Skip per-hit Lucene explanations that LuceneBqlAdapter would discard.

    The adapter projects LuceneHit to (doc_id, score) before SIEVE computes
    its own matched fields. Only the local search tool uses the borrowed
    engine view. The original engine owns the open reader, lock and searchers.
    """
    from agent_search.retrievers.lucene.adapters import LuceneBqlAdapter
    from agent_search.retrievers.lucene.engine import LuceneStructuredEngine
    from agent_search.tools.search_bql.tool import SearchBql

    search = workspace["search_s"]
    if (type(search) is not SearchBql or search.ranking != "bm25"
            or type(search.ex) is not LuceneBqlAdapter or search.ex.dense is not None
            or type(search.ex._engine) is not LuceneStructuredEngine):
        raise ValueError("Expected the unwrapped pinned Lucene BM25 tool")
    original = search.engine
    engine = search.ex._engine
    # Open on the owner, once. The shallow copy never opens or closes an index.
    engine._ensure_open()
    borrowed = copy(engine)
    stats = Explanations()
    borrowed._matched_fields = stats.omit
    try:
        search.engine = {**original, "bql": LuceneBqlAdapter(borrowed)}
        yield stats
    finally:
        search.engine = original
