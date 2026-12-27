"""Extractive, question-conditioned packing. No draft, labels, or dataset metadata."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
import unicodedata


@dataclass(frozen=True)
class Passage:
    source: str
    kind: str
    text: str


@dataclass(frozen=True)
class Card:
    source: str
    title: str
    text: str
    fresh: bool = False


def compact(text):
    return " ".join(text.split())


def words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


# Remove grammatical glue only. Negation, dates, directions, and numbers are retained.
_GLUE = frozenset("a an the of in on at as to by from for with and or is was are were be "
                  "been have has had do does did who whom whose what which when where how "
                  "that this it its he she his her they their".split())


def terms(text):
    return frozenset(words(text)) - _GLUE


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def payload(cards):
    """Only local one-based ordinals, visible titles and continuous text leave this module."""
    return [[i, c.title, c.text] for i, c in enumerate(cards, 1)]


def bytes_used(cards):
    return len(wire(payload(cards)).encode("utf8"))


def windows(text, width=560):
    """Preserve boundaries where possible. Keep overlap when splitting long sentences."""
    start = 0
    while start < len(text):
        if len(text) - start <= width:
            yield text[start:]
            break
        limit = start + width
        boundary = max(text.rfind(mark, start + width//2, limit) for mark in (". ", "? ", "! "))
        if boundary > start:
            yield text[start:boundary+1]
            start = boundary + 2
        else:
            end = text.rfind(" ", start + width//2, limit)
            end = limit if end < 0 else end
            yield text[start:end]
            start = text.find(" ", end-80, end) + 1 or end


def pack(question, passages, *, limit=6400, focus="", new=(), pinned=()):
    """Diversify sources and cover bridges without ever reading a proposed answer.

    Rare question terms select seed spans. Their other terms propagate one weak
    relevance signal to adjacent facts. Previously selected or new cards can get
    priority on the second turn. The budget covers serialized evidence bytes.
    """
    if limit < 2:
        raise ValueError("Invalid evidence limit")
    old, extra = tuple(passages), tuple(new)
    titles = {}
    for span in old + extra:
        if span.kind == "title":
            titles[span.source] = compact(span.text)[:120]
    candidates = {}
    for i, span in enumerate(old + extra):
        if span.kind not in ("snippet", "fetch", "extra") or not span.source:
            continue
        for text in windows(compact(span.text)):
            if not text or not words(text):
                continue
            key = (span.source, text)
            prev = candidates.get(key)
            # Identical observations must not count as fresh evidence.
            fresh = prev[0].fresh if prev else i >= len(old)
            body = span.kind != "snippet" or bool(prev and prev[1])
            card = Card(span.source, titles.get(span.source, ""), text, fresh)
            candidates[key] = (card, body, i)
    if not candidates:
        return ()
    rows = list(candidates.values())
    q, f = terms(question), terms(focus)
    bags = [terms(c.title + " " + c.text) for c, _, _ in rows]
    df = Counter(w for bag in bags for w in bag)
    weights = {w: 1 + math.log((1+len(bags))/(1+n)) for w, n in df.items()}

    def mass(bag):
        return math.fsum(weights[w] for w in sorted(bag))

    base = [mass(bag & q) + 1.5*mass(bag & f) for bag in bags]
    seeds = sorted(range(len(bags)), key=lambda i: -base[i])[:4]
    bridge = set().union(*(bags[i] for i in seeds if base[i] > 0)) - q - f
    marked = {(c.source, c.text) for c in pinned}
    ranking = []
    for i, (c, body, position) in enumerate(rows):
        bag = bags[i]
        value = (base[i] + .22*mass(bag & bridge) + .5*mass(terms(c.title) & (q|f))
                 + 2*body + (position+1)/max(1, len(old)+len(extra)))
        priority = 2 if (c.source, c.text) in marked else int(c.fresh)
        ranking.append((priority, value, i))
    ranking.sort(key=lambda v: (-v[0], -v[1], v[2]))
    # Interleave different sources before consuming more windows from one source.
    order = []
    depth = Counter()
    for priority, value, i in ranking:
        c = rows[i][0]
        level = depth[c.source]
        depth[c.source] += 1
        order.append((priority, value / (1+level), i))
    order.sort(key=lambda v: (-v[0], -v[1], v[2]))
    chosen = []
    used = 2
    for _, _, i in order:
        c = rows[i][0]
        if any(c.source == prev.source and c.text in prev.text for prev in chosen):
            continue
        index = len(chosen) + 1
        size = len(wire([index, c.title, c.text]).encode("utf8")) + int(bool(chosen))
        if used + size <= limit:
            chosen.append(c)
            used += size
        if used + 10 >= limit:
            break
    assert bytes_used(chosen) == used
    return tuple(chosen)


def query_key(text):
    text = re.sub(r"\[(?:title|body|section|infobox)\]", " ", text, flags=re.I)
    return frozenset(words(text)) - {"and", "or", "not"}


def target_query(proposed, question, cards, previous):
    """Bound one plain lexical query, require grounding, and skip repeated term sets."""
    if not proposed or len(proposed) > 240:
        return ""
    pieces = re.findall(r"[^\W_]+", proposed)
    pieces = list(dict.fromkeys(t for t in pieces if t.casefold() not in {"and", "or", "not"}))
    if not 2 <= len(pieces) <= 16:
        return ""
    query = " ".join(pieces)
    anchors = terms(question).union(*(terms(c.text + " " + c.title) for c in cards))
    if not terms(query) & anchors or len(terms(query)) < 2:
        return ""
    if query_key(query) in {query_key(s) for s in previous}:
        return ""
    return query


def read_rank(query, listing, previous):
    """Select a single relevant, not-yet-read source from the returned listing."""
    opened = {p.source for p in previous if p.kind in ("fetch", "extra")}
    titles = [p for p in listing if p.kind == "title"]
    tokens = terms(query)
    scores = []
    for i, title in enumerate(titles, 1):
        if title.source in opened:
            continue
        contents = " ".join(p.text for p in listing if p.source == title.source)
        matches = len(terms(contents) & tokens)
        if matches:
            scores.append((matches, len(terms(title.text) & tokens), -i))
    return -max(scores)[2] if scores else 0
