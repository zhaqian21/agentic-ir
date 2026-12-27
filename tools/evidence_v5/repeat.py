"""Skip only demonstrably redundant long SIEVE searches, preserving rank state."""
from __future__ import annotations

from collections import Counter
import re

from tools.evidence_v3.sieve import search_args
from tools.evidence_v4.compact import Turn, split_cards

_FAILURE = re.compile(r"\nBQL (parse|type) error:")
_ROW = re.compile(r"(?m)^  \d+[ ~] ")


def key(name, args, count, width):
    parsed = search_args(args) if name == "search_s" else None
    if parsed and count(parsed[0]) >= width:
        return parsed
    return None


def diagnosis(query, text):
    """Only the pinned parser/typechecker failures, never empty hits or backend errors."""
    if "\n" in query or "\r" in query or _ROW.search(text):
        return ""
    if not text.startswith("search: " + query + "  ->  "):
        return ""
    m = _FAILURE.search(text)
    if not m or text.index("\n") != m.start():
        return ""
    return m[1]


class Guard:
    """One new workspace per question on a fixed deterministic index.

    No reuse across different query strings, k, failed backends or changed hit lists.
    A rejected parse/type check leaves the last successful ranking intact.
    """

    def __init__(self, workspace, count, width):
        self._ws, self._count, self._width = workspace, count, width
        self._saved = {}
        self.stats = Counter()

    def __getattr__(self, name):
        return getattr(self._ws, name)

    def __getitem__(self, name):
        return self._ws[name]

    def run(self, name, args):
        k = key(name, args, self._count, self._width)
        if k is None:
            return self._ws.run(name, args)
        self.stats["long"] += 1
        previous = self._saved.get(k)
        if previous is not None:
            text, ids = previous
            if ids is None or ids == tuple(self._ws.last_hits):
                self.stats["skipped_failure" if ids is None else "skipped_listing"] += 1
                return text
        text = self._ws.run(name, args)
        if diagnosis(k[0], text):
            self._saved[k] = text, None
        else:
            ids = tuple(self._ws.last_hits)
            if ids and split_cards(Turn(name, text, ids)):
                self._saved[k] = text, ids
        return text
