"""Episode-local view of previously displayed rows and reads, independent of gold data."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import re

from .lexical import bare, clauses, concepts, normalized, present, terms


@dataclass(frozen=True)
class Card:
    rank: int
    doc: str
    title: str
    headings: tuple[str, ...]
    keys: tuple[str, ...]
    snippet: str
    fallback: bool = False


@dataclass(frozen=True)
class Observation:
    # 'read' parts are (opaque id, resolved section, shown body).
    kind: str
    query: str = ""
    k: int = 5
    cards: tuple[Card, ...] = ()
    parts: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class Option:
    doc: str
    rank: int
    section: str


@dataclass(frozen=True)
class Search:
    query: str
    k: int
    yield_rate: float

    @cached_property
    def terms(self):
        return terms(bare(self.query))


class History:
    """Each instance belongs to one question; no model, retriever or future trace handle."""
    def __init__(self, question):
        self.question = question
        self.needs = concepts(question)
        self.sources = []
        self.queries = []
        self.latest = ()
        self.tried = set()
        self.seen = set()
        self.shown = set()
        self.stale = 0
        self.last = None

    def add(self, obs):
        self.last = obs
        if obs.kind == "search":
            self.latest = obs.cards
            seen_now = {c.doc for c in obs.cards}
            new_docs = seen_now - self.seen
            new_clue = False
            for card in obs.cards:
                snippet = normalized(card.snippet)
                if (snippet and (card.doc, snippet) not in self.shown and
                        (concepts(card.snippet) - concepts(card.title)) & self.needs):
                    new_clue = True
                self.shown.add((card.doc, snippet))
                self.sources.append((card.doc, "snippet", card.snippet))
            self.seen.update(seen_now)
            self.queries.append(Search(obs.query, obs.k, len(new_docs) / max(1, len(seen_now))))
            self.stale = 0 if new_docs or new_clue else self.stale + 1
        elif obs.kind == "read":
            for doc, section, body in obs.parts:
                self.tried.add((doc, normalized(section)))
                text = normalized(body)
                if text and (doc, text) not in self.shown:
                    self.stale = 0
                    self.shown.add((doc, text))
                    self.sources.append((doc, "read", body))
        else:
            # Unknown tool output breaks the chain; never assume it was unsuccessful.
            self.stale = 0
            self.latest = ()

    def confirmed(self, card):
        """Require independent evidence of the subject. Ignore the row's own excerpt."""
        m = re.search(r"\s*\(([^()]+)\)\s*$", card.title)
        core = normalized(card.title[:m.start()] if m else card.title)
        if not terms(core):
            return False
        outside = [normalized(self.question)]
        outside.extend(t for old in self.queries for t in clauses(old.query))
        if len(terms(core)) > 1:
            outside.extend(normalized(text) for doc, _, text in self.sources if doc != card.doc)
        if not any(present(core, t) for t in outside):
            return False
        if m:
            # Require explicit support for a disambiguating number or type.
            qualifiers = concepts(m[1])
            if not qualifiers or not any(qualifiers <= concepts(s) for s in outside):
                return False
        return True

    def search_score(self, query):
        """Balance query novelty with the observed new-document yield of its closest neighbors."""
        current = terms(bare(query))
        if not current or not self.queries:
            return 1.0
        if any(query.strip() == q.query.strip() for q in self.queries):
            return 0.0
        similarities = [(len(current & q.terms) / len(current | q.terms), q.yield_rate)
                        for q in self.queries]
        best = max(s for s, _ in similarities)
        if not best:
            return 1.0
        neighbors = [v for s, v in similarities if s == best]
        return ((1 - best) + sum(neighbors) / len(neighbors)) / 2
