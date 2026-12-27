"""Extractive views. Every selected span is literal text from one opened document."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

from tools.evidence_v3.lexical import bare, concepts, names, normalized, present

_FETCH = re.compile(r"^(fetch:\n  \[([^\s\]]+) §([^\]\n]+)\])  (.+)$", re.S)
_SPLIT = re.compile(r"(?<=[.!?。！？])\s+(?=\S)|\n+")
_MARKERS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            "[same passage as tool result ", "\n  [", "ERROR:")
_GAP = "\n[…]\n"


@dataclass(frozen=True)
class Read:
    header: str
    doc: str
    section: str
    text: str


def unpack(text):
    m = _FETCH.fullmatch(text)
    if not m or any(mark in m[4] for mark in _MARKERS) or "<" in m[1]:
        return None
    if m[4].startswith("(no facts on this document:"):
        return None
    return Read(*m.groups())


@dataclass(frozen=True)
class Span:
    heading: str
    text: str
    words: frozenset[str]


def split(text, count, target):
    """Group adjacent complete sentences, never cross a heading or chop a fact."""
    heading, buf = "", []

    def flush():
        if buf:
            content = text[buf[0]:buf[-1]].strip()
            if content:
                yield Span(heading, content, frozenset(concepts(content)))
            buf.clear()

    start = 0
    for end in [m.start() for m in _SPLIT.finditer(text)] + [len(text)]:
        item = text[start:end].strip()
        if item.startswith("## "):
            yield from flush()
            heading = item
        elif item:
            if buf and count(text[buf[0]:end].strip()) > target:
                yield from flush()
            buf.extend((start, end))
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    yield from flush()


def render(parts, indices):
    out, last = [], -2
    for i in sorted(indices):
        p = parts[i]
        continuous = i == last + 1 and p.heading == parts[last].heading
        if out:
            out.append("\n" if continuous else _GAP)
        if p.heading and not continuous:
            out.append(p.heading + "\n")
        out.append(p.text)
        last = i
    return "".join(out)


def ordered(parts, question, query, title, *, gap=None):
    """Prefer uncovered question constraints, then supporting anchors and context.

    Inverse document frequency is computed *inside this read*. A previously covered
    term has diminishing returns. No global vocabulary, document priors or fitted weights.
    """
    topic = concepts(title)
    need = concepts(question) - topic if gap is None else set(gap)
    anchors = concepts(bare(query)) | topic
    phrases = {n for t in (question, bare(query)) for n in names(t) if " " in n}
    df = Counter(w for p in parts for w in p.words)
    idf = {w: 1 + math.log((1 + len(parts)) / (1 + n)) for w, n in df.items()}
    features = {}
    for i, p in enumerate(parts):
        hits = p.words & need
        if not hits and gap is not None:
            continue
        links = p.words & anchors
        heading = concepts(p.heading) & need
        if hits or links or heading:
            multi = sum(present(name, normalized(p.text)) for name in phrases)
            features[i] = hits, links, heading, multi
    used = Counter()
    while features:
        def priority(i):
            hits, links, heading, multi = features[i]
            def gain(words):
                return sum(idf.get(w, 1.) / (1 + used[w]) for w in sorted(words))
            return (bool(hits), gain(hits), gain(heading), multi, gain(links), -i)
        best = max(features, key=priority)
        yield best
        used.update(parts[best].words)
        del features[best]


def focus(read, question, query, title, count, width):
    """Keep the opening, relevant passages and adjacent context inside 16 snippet widths."""
    limit = 16 * width
    if (normalized(read.section) == "infobox" or count(read.text) <= limit
            or "(truncated" in read.text):
        return None
    parts = list(split(read.text, count, 2 * width))
    if len(parts) < 2 or count(parts[0].text) > limit:
        return None
    label = read.header + "  [selected excerpts]\n"
    keep = {0}
    matched = []
    for i in ordered(parts, question, query, title):
        if count(label + render(parts, keep | {i})) <= limit:
            keep.add(i)
            matched.append(i)
        if limit - count(label + render(parts, keep)) < width:
            break
    # Skip weak, title-only matches. Do not discard the last occurrence of a
    # question/query constraint merely because another term won the budget.
    wanted = (concepts(question) | concepts(bare(query))) - concepts(title)
    found = wanted & set().union(*(p.words for p in parts))
    covered = set().union(*(parts[i].words for i in keep))
    if not matched or not found or not found <= covered:
        return None
    # Prefer local context over unrelated filler. Retain original document order.
    for i in matched:
        for j in (i - 1, i + 1):
            if (0 <= j < len(parts) and parts[j].heading == parts[i].heading
                    and count(label + render(parts, keep | {j})) <= limit):
                keep.add(j)
    result = label + render(parts, keep)
    return result if len(keep) < len(parts) and count(result) <= limit else None


def supplement(read, question, query, title, gap, shown, count, width):
    """One gap-bearing paragraph from the nominated read, with a traceable source."""
    parts = list(split(read.text, count, 2 * width))
    label = "[additional excerpt] " + read.header.split("\n  ", 1)[1] + "\n"
    for i in ordered(parts, question, query, title, gap=gap):
        if any(present(normalized(parts[i].text), normalized(s)) for s in shown):
            continue
        if "(truncated" in parts[i].text:
            continue
        keep = {i}
        if count(label + render(parts, keep)) > 4 * width:
            continue
        for j in (i - 1, i + 1):
            if (0 <= j < len(parts) and parts[j].heading == parts[i].heading
                    and count(label + render(parts, keep | {j})) <= 4 * width):
                keep.add(j)
        return label + render(parts, keep)
    return ""
