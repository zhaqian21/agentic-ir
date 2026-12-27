"""Replace exact recurrences in the retained SIEVE window with backward references."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re


# Keep the current rank and fallback flag, the opaque id and the original quoted title.
_START = re.compile(r"(?m)^  [0-9]+[ ~] ")
_CARD = re.compile(
    r"""  ([1-9][0-9]*)([ ~]) ((\S+)  (?:'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*"))"""
    r"  §\[.*?\]  ib\[.*?\]  matched: .+", re.DOTALL)
_FETCH = re.compile(r"^(fetch:\n  \[[^\]\n]+ §[^\]\n]+\])  \S", re.DOTALL)


@dataclass(frozen=True)
class Turn:
    name: str
    text: str
    hits: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Packed:
    text: str
    cards: int = 0
    reads: int = 0
    saved: int = 0


def wrap(text):
    return "<tool_response>\n" + text + "\n</tool_response>"


def split_cards(turn):
    """Refuse partial/malformed listings, including ambiguous embedded row boundaries."""
    header = turn.text.partition("\n")[0]
    if not header.startswith("search: ") or "  ->  " not in header:
        return ()
    positions = [m.start() for m in _START.finditer(turn.text)]
    if not positions or positions[0] != len(header) + 1:
        return ()
    parts = []
    for rank, (start, end) in enumerate(zip(positions, positions[1:] + [len(turn.text) + 1]), 1):
        row = turn.text[start:end - 1]
        m = _CARD.fullmatch(row)
        if not m or m[1] != str(rank):
            return ()
        parts.append((m[4], row[:m.end(3)], row[m.start(2):], row))
    ids = tuple(p[0] for p in parts)
    if len(set(ids)) != len(ids) or (turn.hits is not None and ids != turn.hits):
        return ()
    return parts


class Window:
    """Memoize work on the common prefix, never evidence outside the selected messages."""

    def __init__(self, count, tag="s"):
        if tag not in ("s", "bqldos", "bqlds"):
            raise ValueError("Unsupported SIEVE tool pair")
        self.search = "search_" + tag
        self.fetch = "fetch_" + tag
        self._cost = lru_cache(maxsize=256)(count)
        self._reset()

    def _reset(self):
        self._turns = []
        self._packed = []
        self._anchor = {}

    def _pack(self, turn, pos):
        text = turn.text
        unchanged = Packed(text)
        if not text or any(marker in text for marker in (
                "ERROR:", "<tool_response>", "</tool_response>", "(truncated",
                "[same card as tool result ", "[same passage as tool result ")):
            return unchanged

        if turn.name == self.search:
            rows = split_cards(turn)
            if not rows:
                return unchanged
            output = [text.partition("\n")[0]]
            changed = 0
            for rank, (_, prefix, payload, row) in enumerate(rows, 1):
                # payload excludes only the current rank. Match even whitespace,
                # fields, excerpts and fallback status. Never fold by id alone.
                key = ("card", payload)
                source = self._anchor.get(key)
                if source is None:
                    self._anchor[key] = (pos, rank)
                    output.append(row)
                else:
                    idx, old_rank = source
                    output.append(f"{prefix}  [same card as tool result {idx}, rank {old_rank}]")
                    changed += 1
            if not changed:
                return unchanged
            proposed = Packed("\n".join(output), cards=changed)
        elif turn.name == self.fetch:
            m = _FETCH.match(text)
            if not m or text.count("\n  [") != 1:
                return unchanged
            key = ("read", text)
            source = self._anchor.setdefault(key, pos)
            if source == pos:
                return unchanged
            proposed = Packed(f"{m[1]}  [same passage as tool result {source}]", reads=1)
        else:
            return unchanged

        saved = self._cost(wrap(text)) - self._cost(wrap(proposed.text))
        if saved <= 0:
            return unchanged
        return Packed(proposed.text, proposed.cards, proposed.reads, saved)

    def render(self, turns):
        """Turns must be the exact suffix retained for this request after budget checks."""
        n = len(self._turns)
        if len(turns) < n or self._turns != list(turns[:n]):
            self._reset()
            n = 0
        for pos, turn in enumerate(turns[n:], n + 1):
            self._packed.append(self._pack(turn, pos))
            self._turns.append(turn)
        return tuple(self._packed)

    def messages(self, messages, history):
        """Only transform matched tool messages in the pinned text-loop layout.

        Edited history, template drift, partial last observations and missing
        prefixes fail open. Raw steps remain intact for V3 and the scorer.
        """
        n, odd = divmod(len(messages) - 2, 2)
        if odd or n <= 0 or n > len(history):
            return messages
        turns = []
        for i, step in enumerate(history[-n:]):
            assistant, user = messages[2 + 2*i:4 + 2*i]
            text = step.observation or ""
            if assistant != {"role": "assistant", "content": step.raw_output or ""}:
                return messages
            if user != {"role": "user", "content": wrap(text)}:
                return messages
            ids = getattr(step, "hit_ids", None)
            turns.append(Turn(step.name, text, tuple(ids) if ids is not None else None))
        packed = self.render(turns)
        out = list(messages)
        for i, row in enumerate(packed):
            if row.saved:
                out[3 + 2*i] = {"role": "user", "content": wrap(row.text)}
        return out
