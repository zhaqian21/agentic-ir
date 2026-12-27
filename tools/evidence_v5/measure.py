"""Post-hoc audit of visible, attributed evidence. The controller does not import this."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from agent_search.evaluation.doc_scoring import answer_in_evidence
from tools.evidence_v3.sieve import display
from evidence_controller.controller import read_parts

_EXTRA = "\n[additional excerpt] "
_HEAD = re.compile(r"(?m)^## (.*?)$")
_OMIT = re.compile(r"\n\[…\]\n|\n\.\.\.\(truncated")
_OPEN, _CLOSE = "<tool_response>\n", "\n</tool_response>"


@dataclass(frozen=True)
class Fragment:
    doc: str
    kind: str
    text: str


def _body(doc, kind, text):
    if text.startswith("[same passage as tool result "):
        return
    text = text.removeprefix("[selected excerpts]\n")
    for span in _OMIT.split(text):
        for piece in _HEAD.split(span):
            if piece.strip():
                yield Fragment(doc, kind, piece.strip())


def fragments(name, wrapped):
    if not (wrapped.startswith(_OPEN) and wrapped.endswith(_CLOSE)):
        return
    text = wrapped[len(_OPEN):-len(_CLOSE)]
    if name == "search_s":
        listing, _, extra = text.partition(_EXTRA)
        for card in display(listing):
            yield Fragment(card.doc, "title", card.title)
            if card.snippet:
                yield Fragment(card.doc, "snippet", card.snippet)
        if extra:
            m = re.fullmatch(r"\[(\S+) §[^\]\n]+\]\n(.+)", extra, re.S)
            if not m:
                raise ValueError("Invalid supplemental citation")
            yield from _body(m[1], "extra", m[2])
    if name == "fetch_s":
        for doc, _, body in read_parts(text):
            yield from _body(doc, "fetch", body)


def visible(tape, pos):
    """The actual displayed evidence at model request pos (zero-based)."""
    prompt = tape.prompts[pos]
    n, odd = divmod(len(prompt) - 2, 2)
    if odd or n > pos:
        raise ValueError("Invalid prompt shape")
    for step, m in zip(tape.steps[pos - n:pos], prompt[3::2], strict=True):
        if m["role"] != "user":
            raise ValueError("Expected a tool response")
        yield from fragments(step.name, m["content"])


def score(tape, answer, support):
    """Check answer exposure at every request. Never concatenate across sources."""
    @lru_cache(maxsize=1024)
    def found(text):
        return answer_in_evidence(answer, [text])

    first = first_gold = 0
    sources = set()
    for i in range(len(tape.prompts)):
        current = list(visible(tape, i))
        matches = {f.doc for f in current if found(f.text)}
        if matches and not first:
            first = i + 1
        if matches & support and not first_gold:
            first_gold = i + 1
        sources.update(matches)
    opened = {f.doc for f in current if f.kind in {"fetch", "extra"}}
    extras = [f for f in current if f.kind == "extra"]
    return dict(
        literal=int(bool(matches)), supported=int(bool(matches & support)),
        earliest=first, earliest_support=first_gold, any_literal=int(bool(sources)),
        used_docs=len(opened), used_gold=len(opened & support),
        extra_matches=int(any(found(f.text) for f in extras)),
        extra_supported=int(any(f.doc in support and found(f.text) for f in extras)),
    )
