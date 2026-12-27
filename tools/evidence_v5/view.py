"""Append-only, bounded changes layered on the V4 retained message window."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re

from tools.evidence_v3.lexical import bare, concepts, normalized, present
from tools.evidence_v3.sieve import display, search_args
from tools.evidence_v4.compact import Turn, split_cards, wrap
from .passages import focus, supplement, unpack
from .repeat import diagnosis, key


@dataclass(frozen=True)
class Options:
    select: bool = True
    read: bool = True
    repeat: bool = True


@dataclass(frozen=True)
class Edit:
    step: int
    kind: str
    doc: str = ""
    scanned: int = 0
    # Private audit detail. No page text or question ids required for aggregation.
    delta: int = 0


def _rows(step):
    text = step.observation
    rows = split_cards(Turn(step.name, text))
    if not rows or any(x in text for x in ("<tool_", "</tool_", "ERROR:")):
        return ()
    cards = tuple(display(text))
    if tuple((c.rank, c.doc) for c in cards) != tuple(
            (i, row[0]) for i, row in enumerate(rows, 1)):
        return ()
    return cards


def _safe_doc(doc):
    return bool(re.fullmatch(r"[\w.:-]+", doc))


class View:
    """The reader takes a single already-visible id and returns one native fetch.

    The callback has no access to gold data. Evaluate each completed tool at most
    once, including on retries. Edits are applied to a copy of the packed messages.
    """

    def __init__(self, question, reader, count, width, options=Options()):
        if width <= 0:
            raise ValueError("Use a positive snippet width")
        self.question, self.reader = question, reader
        self.count, self.width, self.options = lru_cache(maxsize=512)(count), width, options
        self.events = []
        self._edits = []
        self._seen = defaultdict(list)
        self._opened = set()
        self._attempted = False
        self._titles = {}
        self._queries = {}
        self._long = {}
        self._disabled = False

    def _target(self, query, cards, header):
        if "0 exact matches" in header or self._attempted or not self.options.read:
            return None
        active = normalized(bare(query))
        question = normalized(self.question)
        choices = []
        for card in cards:
            if card.fallback or card.doc in self._opened or not _safe_doc(card.doc):
                continue
            title = normalized(card.title)
            topic = concepts(title)
            if not topic:
                continue
            direct = present(title, active)
            known = present(title, question)
            repeated = card.doc in self._seen
            # Never follow an ungrounded row on the strength of its own prose.
            if not (direct or (repeated and known)):
                continue
            if len(topic) == 1 and not (known or repeated or active == title):
                continue
            shown = self._seen.get(card.doc, []) + [card.snippet]
            need = concepts(self.question) - topic
            gap = need - set().union(*(concepts(s) for s in shown))
            if not gap:
                continue
            labels = set().union(*(concepts(s) for s in (*card.headings, *card.keys)))
            # Rank is only a tie-breaker. The opaque id is used for equality and routing.
            priority = (direct and known, repeated, len(gap & labels),
                        len(need & concepts(card.snippet)), len(topic), -card.rank)
            choices.append((priority, card, gap, shown))
        if choices:
            return max(choices, key=lambda x: x[0])[1:]
        return None

    def _search(self, pos, step, raw, packed):
        parsed = search_args(step.args)
        if not parsed:
            return raw, packed
        query, _ = parsed
        text = step.observation
        if self.options.repeat and key(step.name, step.args, self.count, self.width):
            identity = (parsed, raw, text)
            anchor = self._long.setdefault(identity, pos)
            failure = diagnosis(query, text)
            if failure:
                marker = ("BQL " + failure + " error. No new results. "
                          "Use a shorter well-formed query or fetch from the last good listing.")
                if self.count(wrap(marker)) < self.count(packed):
                    self.events.append(Edit(pos, "diagnostic", delta=self.count(wrap(marker)) - self.count(packed)))
                    packed = wrap(marker)
            if anchor < pos and (failure or split_cards(Turn(step.name, text))):
                ref = f"[same search as tool call {anchor}, including k]"
                if self.count(ref) < self.count(raw):
                    self.events.append(Edit(pos, "repeat", delta=self.count(ref) - self.count(raw)))
                    raw = ref
        cards = _rows(step)
        if not cards:
            return raw, packed
        target = self._target(query, cards, text.partition("\n")[0])
        for card in cards:
            self._titles[card.doc] = card.title
            self._queries[card.doc] = query
            self._seen[card.doc].append(card.snippet)
        if target:
            card, gap, shown = target
            self._attempted = True
            observation = self.reader(card.doc)
            read = unpack(observation)
            extra = ""
            if read is not None and read.doc == card.doc:
                extra = supplement(read, self.question, query, card.title, gap, shown,
                                   self.count, self.width)
            self.events.append(Edit(pos, "probe", card.doc, self.count(observation)))
            if extra:
                shown_text = packed.removesuffix("\n</tool_response>") + "\n" + extra + "\n</tool_response>"
                self.events.append(Edit(pos, "excerpt", card.doc,
                                        delta=self.count(shown_text) - self.count(packed)))
                packed = shown_text
        return raw, packed

    def _edit(self, pos, step, raw, packed):
        if step.name == "search_s":
            return self._search(pos, step, raw, packed)
        if step.name == "fetch_s":
            read = unpack(step.observation)
            if read is None:
                return raw, packed
            self._opened.add(read.doc)
            if (self.options.select and packed == wrap(step.observation)
                    and read.doc in self._titles):
                result = focus(read, self.question, self._queries[read.doc], self._titles[read.doc],
                               self.count, self.width)
                if result and self.count(wrap(result)) < self.count(packed):
                    self.events.append(Edit(pos, "focus", read.doc,
                                            delta=self.count(wrap(result)) - self.count(packed)))
                    packed = wrap(result)
        return raw, packed

    def messages(self, messages, history, *, ctx_tokens):
        # A shifted window may no longer contain an anchor. Let V4 handle it.
        if self._disabled or len(messages) != 2 + 2 * len(history):
            return messages
        if len(self._edits) > len(history):
            return messages
        out = list(messages)
        for i, step in enumerate(history):
            a, u = messages[2 + 2*i:4 + 2*i]
            source = step.raw_output or ""
            if (a != {"role": "assistant", "content": source} or u.get("role") != "user"
                    or not u["content"].startswith("<tool_response>\n")
                    or not u["content"].endswith("\n</tool_response>")):
                return messages
            identity = (step.name, search_args(step.args), step.observation, source, u["content"])
            if i == len(self._edits):
                edit = self._edit(i + 1, step, source, u["content"])
                self._edits.append((identity, edit))
            original, (raw, packed) = self._edits[i]
            if original != identity:
                self._disabled = True
                return messages
            if raw != source:
                out[2 + 2*i] = dict(a, content=raw)
            if packed != u["content"]:
                out[3 + 2*i] = dict(u, content=packed)
        if self._attempted and sum(self.count(x["content"]) for x in out[2:]) > ctx_tokens:
            return messages
        return out

    def stats(self):
        counts = Counter(e.kind for e in self.events)
        return dict(counts, scanned=sum(e.scanned for e in self.events))
