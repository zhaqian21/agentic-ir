"""Append-only evidence-preserving views on top of the repaired repeat-only arm."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

from tools.evidence_v3.sieve import search_args
from tools.evidence_v4.compact import Turn, split_cards, wrap
from tools.evidence_v5.passages import supplement, unpack
from tools.evidence_v5.view import Edit
from .reuse import compile_doc


@dataclass(frozen=True)
class Options:
    memo: bool = True
    pack: bool = True
    probe: bool = True
    coach: bool = True


_HINT = (" Same intent, no new text. Try an unread section or a different constraint. "
         "Check the proposed answer against the requested relation and units.")
_REF = re.compile(r"  \[same card as tool result (\d+), rank (\d+)\]$")


def _echo(step, query, assistant, header):
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate
    parsed = parse_tool_call(assistant) or parse_alternate(assistant)
    if not parsed or parsed[0] != "search_s" or parsed[1] != step.args:
        return header
    bql = compile_doc(query)
    if bql:
        prefix = f"search: {query}  ->  {bql}   "
        if header.startswith(prefix + "("):
            return "search: " + header[len(prefix):]
    return header


def _refs(step, body, pos):
    """Only fold a whole table of resolved V4 back-references.

    Each original anchor stays on screen. The order encodes current rank.
    Never collapse a table containing even one new or modified card.
    """
    rows = split_cards(Turn(step.name, step.observation))
    lines = body.splitlines()
    if not rows or len(lines) != len(rows):
        return body
    links = []
    for (_, prefix, _, _), line in zip(rows, lines):
        m = _REF.fullmatch(line[len(prefix):]) if line.startswith(prefix) else None
        if not m or not 0 < int(m[1]) < pos:
            return body
        links.append(m[1] + "/" + m[2])
    return "[Ranked cards in order (earlier tool result/rank): " + ", ".join(links) + "]"


class View:
    def __init__(self, question, reader, count, width, options):
        self.question, self.reader = question, reader
        self.count, self.width = lru_cache(maxsize=512)(count), width
        self.options = options
        self.events, self.cache = [], []
        self.attempted = self.coached = self.disabled = False

    def _edit(self, pos, step, assistant, packed, gain, space):
        if not gain or not gain.valid or step.name != "search_s":
            return packed
        query, _ = search_args(step.args)
        header, sep, body = packed[len("<tool_response>\n"):-len("\n</tool_response>")].partition("\n")
        if not sep or header != step.observation.partition("\n")[0]:
            return packed
        n = self.count(packed)
        if self.options.pack:
            head = _echo(step, query, assistant, header)
            rows = _refs(step, body, pos)
            shorter = wrap(head + "\n" + rows)
            if self.count(shorter) < n:
                if head != header:
                    self.events.append(Edit(pos, "echo", delta=self.count(wrap(head + "\n" + body)) - n))
                if rows != body:
                    self.events.append(Edit(pos, "table", delta=self.count(shorter) -
                                            self.count(wrap(head + "\n" + body))))
                header, body, packed = head, rows, shorter
        target = gain.target
        if (self.options.probe and not self.attempted and target is not None
                and space >= 4 * self.width):
            self.attempted = True
            text = self.reader(target.doc)
            self.events.append(Edit(pos, "probe", target.doc, self.count(text)))
            read = unpack(text)
            if read and read.doc == target.doc:
                extra = supplement(read, self.question, query, target.title, target.gap,
                                   target.snippets, self.count, self.width)
                if extra:
                    output = wrap(header + "\n" + body + "\n" + extra)
                    if self.count(output) <= space:
                        self.events.append(Edit(pos, "excerpt", read.doc,
                                                delta=self.count(output) - self.count(packed)))
                        return output
        if self.options.coach and not self.coached and gain.stalled:
            output = wrap(header + _HINT + "\n" + body)
            if self.count(output) <= space:
                self.coached = True
                self.events.append(Edit(pos, "coach", delta=self.count(output) - self.count(packed)))
                return output
        return packed

    def messages(self, original, history, gains, limit):
        # In a shifted/retried context, all references must resolve locally.
        if self.disabled or len(original) != 2 + 2 * len(history) or len(history) < len(self.cache):
            return original
        out = list(original)
        total = sum(self.count(x["content"]) for x in out[2:])
        for i, step in enumerate(history):
            a, u = original[2+2*i:4+2*i]
            text = u["content"]
            if (a["role"] != "assistant" or u["role"] != "user"
                    or not text.startswith("<tool_response>\n") or not text.endswith("\n</tool_response>")):
                return original
            identity = step.name, search_args(step.args), step.observation, a["content"], text
            if i == len(self.cache):
                space = limit - total + self.count(text)
                edit = self._edit(i+1, step, a["content"], text, gains.get(i+1), space)
                self.cache.append((identity, edit))
            prev, edit = self.cache[i]
            if prev != identity:
                self.disabled = True
                return original
            if edit != text:
                total += self.count(edit) - self.count(text)
                out[3+2*i] = dict(u, content=edit)
        return out if total <= limit else original

    def stats(self):
        return dict(Counter(e.kind for e in self.events),
                    scanned=sum(e.scanned for e in self.events))
