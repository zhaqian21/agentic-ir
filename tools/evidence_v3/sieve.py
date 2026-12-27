"""Plug into the SIEVE text loop, preserving v1's nomination and the model's exact text on pass."""
from __future__ import annotations

from dataclasses import dataclass
import json
import re

from .history import Card, History, Observation, Option
from .policy import Review, review


def display(observation):
    """Use only actually printed fields. An infobox list may wrap onto a second line."""
    from evidence_controller.controller import cards

    rows = re.split(r"(?m)(?=^  \d+[ ~] \S+  [\x22\x27])", observation)
    for row in rows[1:]:
        # Upstream structure_str appends ",…" *after* the last complete entry.
        line = row.strip("\r\n").replace("\n", " ")
        line = re.sub(r",…(?=\]  (?:ib\[|matched: ))", "", line)
        values = cards(line)
        if len(values) != 1:
            continue
        c = values[0]
        facts = tuple(w.strip() for w in c.keys.split("·") if w.strip() not in {"", "-", "..."}
                      and "…" not in w)
        yield Card(c.rank, c.doc, c.title, tuple(c.headings), facts, c.snippet,
                   row.startswith(f"  {c.rank}~ "))


def search_args(args):
    if not isinstance(args, dict) or set(args) - {"query", "q", "k"} or ("q" in args and "query" in args):
        return None
    q, k = args.get("query", args.get("q")), args.get("k", 5)
    if not isinstance(q, str) or not q.strip() or type(k) is not int or k < 1:
        return None
    return q.strip(), k


def observe(name, args, text, tag):
    if name == "search_" + tag:
        parsed = search_args(args)
        if parsed:
            return Observation("search", *parsed, cards=tuple(display(text)))
    if name == "fetch_" + tag:
        from evidence_controller.controller import read_parts
        return Observation("read", parts=tuple(read_parts(text)))
    return Observation("other")


def nominate(question, history, raw, parse, tag, steps_left):
    """Only this adapter depends on #3. No V2 coefficients or training tables."""
    from evidence_controller.adapter import parse_proposal, visible
    from evidence_controller.controller import decide

    proposal = parse_proposal(raw, parse, tag)
    choice = decide(question, visible(history), proposal, steps_left=steps_left)
    if not choice.change or proposal.kind != "search":
        return None
    return Option(choice.doc, choice.rank, choice.section)


def tool(name, args):
    spec = {"name": name, "arguments": args}
    return "<tool_call>" + json.dumps(spec, ensure_ascii=False) + "</tool_call>"


@dataclass(frozen=True)
class Event:
    call: int
    review: Review
    option: Option | None
    proposed: str
    replacement: str


class EvidencePolicy:
    """One per question. Modes choose the controller, not a continuation from the logs."""
    def __init__(self, base, parser, record, *, tag="s", mode="apply", variant="full",
                 max_steps=100, proposer=nominate):
        if mode not in ("off", "observe", "apply") or variant not in ("read", "redirect", "full"):
            raise ValueError("Unknown policy mode")
        if tag not in ("s", "bqldos", "bqlds") or max_steps < 1:
            raise ValueError("Invalid tool tag or step limit")
        self._base, self._parse, self._record = base, parser, record
        self._mode, self._variant, self._tag = mode, variant, tag
        self._max_steps, self._proposer = max_steps, proposer
        self._reviewed, self._redirected = False, False
        self._state = None
        self._calls = self._observed = 0

    def __getattr__(self, name):
        return getattr(self._base, name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._base, name, value)

    def propose(self, task, history):
        raw = self._base.propose(task, history)
        self._calls += 1
        if (self._mode == "off" or self._redirected or self._calls >= self._max_steps
                or (history and history[-1].name == "budget")
                or getattr(self._base, "last_finish_reason", None) == "length"):
            return raw
        if self._state is None:
            self._state = History(task.query)
        if task.query != self._state.question or len(history) < self._observed:
            raise ValueError("Start a new controller for a new history")
        for step in history[self._observed:]:
            self._state.add(observe(step.name, step.args, step.observation, self._tag))
        self._observed = len(history)
        parsed = self._parse(raw)
        if not parsed or parsed[0] != "search_" + self._tag:
            return raw
        option = None
        if self._variant != "redirect" and not self._reviewed:
            option = self._proposer(task.query, history, raw, self._parse, self._tag,
                                    self._max_steps - self._calls + 1)
            self._reviewed = option is not None
        args = search_args(parsed[1])
        if not args:
            return raw
        query, k = args
        decision = review(self._state, query, k, option, allow_redirect=self._variant != "read")
        proposed = raw
        if decision.action == "read":
            proposed = tool("fetch_" + self._tag, {"rank": option.rank, "section": option.section})
        elif decision.action == "redirect":
            self._redirected = True
            proposed = tool("search_" + self._tag, {"query": decision.query, "k": k})
        self._record(Event(self._calls, decision, option, raw, proposed))
        return proposed if self._mode == "apply" else raw
