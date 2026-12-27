"""One immutable BM25 index, one question. Cache rankings, never tool observations."""
from __future__ import annotations

from functools import lru_cache


class RankingCache:
    """Match the immutable AST or the ordered fallback terms, including k.

    The real search tool still handles parsing, fetch ranks, snippets, zero-hit
    retention, warnings and the first-seen order. Failed calls are never cached.
    """

    def __init__(self, backend):
        if getattr(backend, "dense", None) is not None:
            raise ValueError("Only deterministic lexical ranking can be cached")

        @lru_cache(maxsize=128)
        def exact(expr, k):
            rows, total = backend.run_with_count(expr, k=k)
            return tuple(rows), total

        @lru_cache(maxsize=128)
        def soft(terms, k):
            return tuple(backend.soft_topk(list(terms), k=k))

        self._exact = exact
        self._soft = soft
        self._backend = backend

    def run_with_count(self, expr, k=100):
        rows, total = self._exact(expr, k)
        return list(rows), total

    def soft_topk(self, terms, k=5):
        return list(self._soft(tuple(terms), k))

    def coverage_topk(self, expr, k=5):
        return self._backend.coverage_topk(expr, k=k)

    def stats(self):
        exact, soft = self._exact.cache_info(), self._soft.cache_info()
        return dict(exact_hits=exact.hits, exact_misses=exact.misses,
                    soft_hits=soft.hits, soft_misses=soft.misses)
