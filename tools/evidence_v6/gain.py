"""Measure marginal evidence only after retrieval, without consulting labels."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from evidence_controller.controller import read_parts
from tools.evidence_v3.lexical import bare, concepts, normalized, present
from tools.evidence_v3.sieve import display
from tools.evidence_v4.compact import Turn, split_cards
from .intent import Intent


@dataclass(frozen=True)
class Target:
    doc: str
    title: str
    gap: frozenset[str]
    snippets: tuple[str, ...]


@dataclass(frozen=True)
class Gain:
    step: int
    intent: Intent
    valid: bool = False
    fresh: tuple[str, ...] = ()
    revised: tuple[str, ...] = ()
    links: int = 0
    changed_status: bool = False
    target: Target | None = None

    @property
    def zero_text(self):
        return self.valid and not (self.fresh or self.revised)

    @property
    def stalled(self):
        return self.zero_text and not self.changed_status and self.intent.repeated


def listing(text, hits):
    if any(marker in text for marker in (
            "ERROR:", "<tool_", "</tool_", "[additional excerpt]", "[same card as tool")):
        return ()
    rows = split_cards(Turn("search_s", text, tuple(hits)))
    if not rows:
        return ()
    cards = tuple(display(text))
    if tuple((c.rank, c.doc) for c in cards) != tuple(
            (rank, row[0]) for rank, row in enumerate(rows, 1)):
        return ()
    # Refuse to label a failed parse of a real excerpt as empty evidence.
    for row, c in zip(rows, cards):
        if ("  » " in row[3]) != bool(c.snippet):
            return ()
    return cards


class Ledger:
    """Separate a new page from a different window on an old page.

    The unit of progress is a (source, question concept) pair supplied by a
    primary snippet or explicit read, excluding the page's own title terms.
    A new span is protected even when it supplies no such pair. A changed
    window counts conservatively even if a longer fetch overlaps it.
    """
    def __init__(self, question):
        self.question = normalized(question)
        self.need = concepts(question)
        self.titles = defaultdict(set)
        self.snippets = defaultdict(list)
        self.covered = defaultdict(set)
        self.opened = set()
        self.status = set()

    def read(self, text):
        for doc, _, body in read_parts(text):
            if body:
                self.opened.add(doc)
                self.covered[doc].update(self.need & concepts(body))

    def record(self, pos, intent, query, text, hits):
        cards = listing(text, hits)
        if not cards:
            return Gain(pos, intent)
        soft = "0 exact matches" in text.partition("\n")[0]
        active = normalized(bare(query))
        new, revised, choices = [], [], []
        gain, status = 0, False
        for c in cards:
            d = c.doc
            known = bool(self.titles[d])
            same_title = c.title in self.titles[d]
            if not known:
                new.append(d)
            elif not same_title or (c.snippet and c.snippet not in self.snippets[d]):
                revised.append(d)
            meta = d, c.headings, c.keys, soft or c.fallback
            status |= meta not in self.status
            self.status.add(meta)
            self.titles[d].add(c.title)
            if c.snippet and c.snippet not in self.snippets[d]:
                self.snippets[d].append(c.snippet)
            topic = concepts(c.title)
            wanted = self.need - topic
            linked = (wanted & concepts(c.snippet)) - self.covered[d]
            self.covered[d].update(linked)
            gain += len(linked)
            gap = wanted - self.covered[d]
            if (soft or c.fallback or d in self.opened or not topic or not gap
                    or not re.fullmatch(r"[\w.:-]+", d)):
                continue
            title = normalized(c.title)
            anchor = present(title, self.question)
            direct = present(title, active)
            # A heading can offer an immediate lead. Otherwise wait for an
            # anchored repeat where the same snippet yields no new constraint.
            labels = set().union(*(concepts(s) for s in (*c.headings, *c.keys)))
            explicit = gap & labels
            lagging = same_title and not linked and d not in revised
            if not ((direct and anchor and explicit) or
                    (lagging and (anchor or (direct and (intent.repeated or len(topic) > 1))))):
                continue
            priority = (bool(explicit), anchor, direct, len(explicit), -c.rank)
            target = Target(d, c.title, frozenset(gap), tuple(self.snippets[d]))
            choices.append((priority, target))
        target = max(choices, key=lambda x: x[0])[1] if choices else None
        return Gain(pos, intent, True, tuple(new), tuple(revised), gain, status, target)
