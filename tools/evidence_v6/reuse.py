"""Exact execution equivalence is separate from semantic similarity."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from tools.evidence_v3.sieve import search_args
from tools.evidence_v4.compact import Turn, split_cards
from tools.evidence_v5.passages import unpack


def compile_doc(query):
    from agent_search.retrievers.bql.surface import to_bql
    if "\r" in query or "\n" in query:
        return None
    try:
        return to_bql(query, domain="doc")
    except (ValueError, IndexError, TypeError, RecursionError, AssertionError):
        return None


def direct(args, hits):
    """A single non-ambiguous rank resolved against the *current* listing."""
    from agent_search.tools.fetch.tool import Fetch
    if not isinstance(args, dict):
        return None
    try:
        requests = Fetch._requests(args)
    except (ValueError, TypeError, AttributeError):
        return None
    if len(requests) != 1:
        return None
    rank, section = requests[0]
    if isinstance(rank, str) and re.fullmatch("[0-9]{1,9}", rank):
        rank = int(rank)
    if type(rank) is int and 1 <= rank <= len(hits) and isinstance(section, str):
        return hits[rank - 1], section
    return None


@dataclass(frozen=True)
class Listing:
    query: str
    suffix: str
    ids: tuple[str, ...]


class Reuse:
    """Only for pinned, immutable, no-nudge BM25 with per-question state.

    Restoring an already returned nonempty listing modifies last_hits only.
    Its ids have already been surfaced and registered in the persistent directory.
    The SIEVE tool has no read counter or other side effects on a direct reread.
    """
    def __init__(self, workspace):
        self.workspace = workspace
        self.listings = {}
        self.reads = {}
        self.stats = Counter()

    def run(self, name, args):
        ws = self.workspace
        if name == "fetch_s":
            key = direct(args, ws.last_hits)
            if key is not None and key in self.reads:
                self.stats["fetch_hit"] += 1
                return self.reads[key]
            text = ws.run(name, args)
            read = unpack(text)
            if (key is not None and read and read.doc == key[0]
                    and " (read from " not in read.section):
                self.reads[key] = text
            return text

        parsed = search_args(args) if name == "search_s" else None
        if not parsed:
            return ws.run(name, args)
        q, k = parsed
        compiled = compile_doc(q)
        if not compiled:
            return ws.run(name, args)
        key = compiled, k
        prefix = f"search: {q}  ->  {compiled}   "
        previous = self.listings.get(key)
        if previous is not None:
            self.stats["search_hit"] += 1
            self.stats["surface_changed"] += int(q != previous.query)
            self.stats["restored"] += int(tuple(ws.last_hits) != previous.ids)
            ws.last_hits[:] = previous.ids
            return prefix + previous.suffix
        text = ws.run(name, args)
        ids = tuple(ws.last_hits)
        if (ids and text.startswith(prefix) and split_cards(Turn(name, text, ids))
                and "ERROR:" not in text and "<tool_" not in text and "</tool_" not in text):
            self.listings[key] = Listing(q, text[len(prefix):], ids)
        return text
