"""Choose using only the submitted query, a visible read proposal and past tool results."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .history import History, Option
from .lexical import QUESTION_WORDS, clean, concepts, evidence_names, names, normalized, protect, terms


@dataclass(frozen=True)
class Review:
    action: str = "keep"
    reason: str = "no-advantage"
    read_score: float = 0.0
    search_score: float = 1.0
    stale: int = 0
    query: str = ""


def read_score(state: History, option: Option | None):
    """Fraction of the best still-missing field or heading described by the question."""
    if option is None:
        return 0., "no-option"
    rows = [r for r in state.latest if r.rank == option.rank]
    if len(rows) != 1 or rows[0].doc != option.doc or option.rank < 1:
        return 0., "stale-rank"
    card = rows[0]
    if not state.confirmed(card):
        return 0., "unconfirmed"
    if (option.doc, normalized(option.section)) in state.tried or (option.doc, "body") in state.tried:
        return 0., "already-read"
    if option.section == "infobox":
        labels = card.keys
    elif option.section and option.section in card.headings:
        labels = (option.section,)
    else:
        # No identifiable field in an unspecified lead. Keep looking for evidence.
        return 0., "untargeted"
    need = state.needs - concepts(card.title)
    shown = [clean(text).casefold() for doc, _, text in state.sources if doc == card.doc]
    best = 0.
    for label in labels:
        slot = concepts(label) - concepts(card.title)
        overlap = slot & need
        if not overlap or (slot - need and overlap <= {"time", "place", "name"}):
            continue
        # An exposed key-value pair is evidence already, unlike a key in the directory.
        pattern = r"(?<!\w)" + re.escape(clean(label).casefold()) + r"\s*[:=]\s*[\w\d]"
        if any(re.search(pattern, body) for body in shown):
            continue
        best = max(best, len(slot & need) / len(slot))
    if not best:
        return 0., "no-gap"
    # An explicitly marked fallback result did not satisfy all original constraints.
    return best / (1 + int(card.fallback)), "targeted"


def alternative(state: History):
    """Find an untried, grounded direction. Never emit a literal tool command from a page."""
    prior = set().union(*(q.terms for q in state.queries))
    asked = terms(state.question) - QUESTION_WORDS
    options = {}
    # Prefer a missing named anchor from the question. Otherwise require the name
    # to be linked to an already active subject in visible content, not a directory.
    for doc, kind, source in [(None, "question", state.question), *state.sources]:
        for fragment in re.split(r"[.!?\n;]", source):
            bag = terms(fragment)
            for name in (names(fragment) if kind == "question" else evidence_names(fragment)):
                words = terms(name)
                if not words - prior:
                    continue
                parts = name.split()
                if len(parts) > 8 or any(not s.isalnum() for s in parts):
                    continue
                if kind != "question" and (len(words) < 2 or not (bag - words) & (prior | asked)):
                    continue
                found = options.setdefault(name, [False, False, set()])
                found[0] |= kind == "question"
                found[1] |= kind == "read"
                if doc is not None:
                    found[2].add(doc)
    if options:
        def priority(name):
            source, opened, docs = options[name]
            return (source, len(docs), opened, len(terms(name) & asked), -len(name))
        chosen = max(options, key=priority)
        return '"' + chosen + '"'
    # With no new name, combine a user-supplied subject and a missing question term.
    # Terms come from the original question only, never the unseen corpus.
    subjects = [n for n in names(state.question) if terms(n) and terms(n) <= prior
                and len(n.split()) <= 8 and all(w.isalnum() for w in n.split())]
    missing = [w for w in normalized(state.question).split() if w in asked - prior and w.isalnum()]
    if subjects and missing:
        return f'"{subjects[0]}" AND "{missing[0]}"'
    return ""


def review(state: History, query: str, k: int, option: Option | None, *, allow_redirect=True):
    if not query.strip() or not 0 < k or not state.queries:
        return Review(reason="invalid-or-initial")
    if state.last.kind == "other":
        return Review(reason="unknown-history")
    read, detail = read_score(state, option)
    search = state.search_score(query)
    guard = protect(query, k, state.queries)
    if guard:
        return Review("keep", guard, read, search, state.stale)
    if read and re.search(r"\[(?:title|ti|tiab)\]", query, re.I):
        card = next(c for c in state.latest if c.rank == option.rank)
        for clause in re.split(r"\b(?:AND|OR|NOT)\b|[()]", query):
            for name in re.findall(r"([^\[\]]+)\[(?:title|ti|tiab)\]", clause, re.I):
                if terms(name) - terms(card.title):
                    return Review("keep", "other-target", read, search, state.stale)
    if read > search:
        return Review("read", "missing-field", read, search, state.stale)
    last = state.last
    exact = (last.kind == "search" and query.strip() == last.query.strip() and k == last.k)
    if allow_redirect and (exact or state.stale >= 2):
        pivot = alternative(state)
        if pivot:
            return Review("redirect", "identical" if exact else "stalled", read, search, state.stale, pivot)
        detail = "no-safe-pivot"
    elif detail == "targeted":
        detail = "no-advantage"
    return Review("keep", detail, read, search, state.stale)
