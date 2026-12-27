"""Render SIEVE term-window cards from a question-local cache of word positions."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache


def earliest(positions, terms, size, width):
    """First word window with the most distinct matching query terms.

    A match at word p votes for window starts in [p - width + 1, p].
    Unite overlapping intervals for each term before sweeping their endpoints.
    A repeated word can contribute at most one point to any window.
    """
    if width <= 0:
        raise ValueError("Positive window width required")
    if size <= width or not terms:
        return 0
    changes = defaultdict(int)
    for term in {t.lower() for t in terms}:
        end = -1
        for p in positions.get(term, ()):
            left = max(end + 1, p - width + 1)
            right = min(size - width, p)
            if left <= right:
                changes[left] += 1
                changes[right + 1] -= 1
                end = right
    best = score = start = 0
    for idx in sorted(changes):
        score += changes[idx]
        if score > best:
            best, start = score, idx
    return start


@dataclass
class Document:
    unit: object
    words: list
    positions: dict
    fields: dict


class Listing:
    """Use only documents the real search tool is currently rendering."""

    def __init__(self, search, word_budget=65536):
        from agent_search.corpus.units import code_tokenize

        if word_budget < 1:
            raise ValueError("Expected a positive word budget")
        self._search = search
        self._word_budget = word_budget
        self._docs = OrderedDict()
        self._used = 0
        self._last = None
        self._terms = lru_cache(maxsize=8192)(lambda word: frozenset(code_tokenize(word)))
        self.hits = self.misses = 0

    def _prepare(self, unit):
        from agent_search.corpus.units import code_tokenize
        from agent_search.snippets.base import unit_text
        from agent_search.tools.common import _infobox

        text = unit_text(unit)
        words = text.split()
        positions = defaultdict(list)
        for pos, word in enumerate(words):
            for term in self._terms(word):
                positions[term].append(pos)

        meta = unit.metadata or {}
        sections = unit.section or " ".join(self._search._secs(unit.doc_id))
        facts = " ".join(f"{k} {v}" for k, v in _infobox(unit).items())
        fields = {
            "title": set(code_tokenize(unit.title or unit.qualname or "")),
            "section": set(code_tokenize(sections)),
            "infobox": set(code_tokenize(facts)),
            "author": set(code_tokenize(str(meta.get("author", "")))),
            "date": set(code_tokenize(str(meta.get("date", "")))),
        }
        # An explicitly empty body can still have a code fallback for field matches.
        body = unit.body or unit.code or ""
        fields["body"] = positions.keys() if body == text else set(code_tokenize(body))
        return Document(unit, words, positions, fields)

    def _document(self, unit):
        if self._last is not None and self._last.unit is unit:
            return self._last
        key = id(unit)
        if key in self._docs:
            self._docs.move_to_end(key)
            self._last = self._docs[key]
            return self._last
        doc = self._prepare(unit)
        self.misses += 1
        size = len(doc.words)
        if size <= self._word_budget:
            while len(self._docs) >= 64 or self._used + size > self._word_budget:
                self._used -= len(self._docs.popitem(last=False)[1].words)
            self._docs[key] = doc
            self._used += size
        # At most one oversize document, shared between matched fields and snippet.
        self._last = doc
        return doc

    def matched(self, unit, leaf_toks):
        before = self.misses
        doc = self._document(unit)
        self.hits += int(self.misses == before)
        matches = [name for name, bag in doc.fields.items() if any(t in bag for t in leaf_toks)]
        return ",".join(matches) or "-"

    def excerpt(self, unit, leaf_toks, width):
        from agent_search.tokens import truncate_tokens

        if width <= 0:
            return self._search.snippet.render(unit, leaf_toks, width=width)
        doc = self._document(unit)
        first = earliest(doc.positions, leaf_toks, len(doc.words), width)
        return truncate_tokens(" ".join(doc.words[first:first+width]), width, "")


@contextmanager
def reuse_words(workspace, *, tag="s"):
    """Replace two display methods on a single episode tool, never the shared corpus."""
    from agent_search.snippets.term_window import TermWindow
    from agent_search.tools.budgets import SNIPPET_TOKENS
    from agent_search.tools.search_bql.tool import SearchBql

    search = workspace["search_" + tag]
    if (type(search) is not SearchBql or type(search.snippet) is not TermWindow
            or "_matched_fields" in vars(search) or "_best_line" in vars(search)):
        raise ValueError("Expected a fresh SIEVE TermWindow search tool")
    listing = Listing(search)

    def best(unit, leaf_toks, width=SNIPPET_TOKENS):
        return listing.excerpt(unit, leaf_toks, width)

    try:
        search._matched_fields = listing.matched
        search._best_line = best
        yield listing
    finally:
        del search._matched_fields
        del search._best_line
