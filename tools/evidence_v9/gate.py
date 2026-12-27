"""Decide whether one more lookup can address a named, grounded evidence gap."""
from __future__ import annotations

from dataclasses import dataclass
from .context import (Card, bytes_used, compact, pack, query_key, target_query,
                      terms, windows)
from .proof import key, matches


@dataclass(frozen=True)
class Admission:
    reason: str
    query: str = ""
    recovered: tuple[Card, ...] = ()


def _present(fact, card):
    return matches(fact, card.title) or matches(fact, card.text)


def _covered(text, cards):
    return any(key(text) in key(c.text) for c in cards)


def _usable(card, anchor, detail):
    return (_present(anchor, card)
            and bool(terms(card.text + " " + card.title) & detail))


def _reopen(spans, cards, anchor, detail):
    """Check already displayed uncompressed material before dispatching a new tool."""
    titles = {p.source: compact(p.text)[:120] for p in spans if p.kind == "title"}
    for span in spans:
        if span.kind not in ("fetch", "snippet", "extra"):
            continue
        for text in windows(compact(span.text)):
            c = Card(span.source, titles.get(span.source, ""), text)
            if (_usable(c, anchor, detail) and detail <= terms(c.title + " " + text)
                    and not _covered(text, cards)):
                return c
    return None


def consider(question, finding, cards, previous, spans, allowance):
    """Structural utility test, not a probability calibrated on evaluation labels."""
    if finding.status != "gap":
        return Admission("not_one_gap")
    anchor = finding.anchor
    if not (matches(anchor, question) or
            any(key(anchor) == key(p.value) for p in finding.premises)):
        return Admission("unproven_anchor")
    if not finding.premises:
        return Admission("no_confirmed_link")
    query = target_query(finding.query, question, cards, ())
    subject = terms(anchor)
    detail = terms(query) - subject
    if not query or not subject or not subject <= terms(query) or not detail:
        return Admission("unfocused")
    if any(_usable(c, anchor, detail) and detail <= terms(c.title + " " + c.text)
           for c in cards):
        return Admission("already_visible")
    known = _reopen(spans, cards, anchor, detail)
    if known and bytes_used((*cards, known)) <= bytes_used(cards) + allowance:
        return Admission("restored", recovered=(known,))
    if any(terms(query) <= query_key(old) for old in previous):
        return Admission("covered_query")
    return Admission("search", query=query)


def append_only(question, cards, finding, extra, extra_bytes):
    """Original cards keep their text, local ordinal, source and order.

    Evaluate only new windows. Prefer anchor plus relation to weaker matches.
    No previously displayed passage can be displaced, even by a very long fetch.
    """
    base = tuple(cards)
    if extra_bytes < 0:
        raise ValueError("Negative evidence allowance")
    if not extra_bytes:
        return base
    seen = list(base)
    allowed = bytes_used(base) + extra_bytes
    detail = terms(finding.query) - terms(finding.anchor)
    candidates = pack(question, (), new=extra, focus=finding.query, limit=extra_bytes*3)

    def preference(c):
        overlap = terms(c.title + " " + c.text) & detail
        return (_usable(c, finding.anchor, detail), _present(finding.anchor, c), len(overlap))

    for c in sorted(candidates, key=preference, reverse=True):
        if _covered(c.text, seen):
            continue
        if not (_present(finding.anchor, c) or terms(c.text) & detail):
            continue
        if bytes_used([*seen, c]) <= allowed:
            seen.append(c)
    return tuple(seen)
