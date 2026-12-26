"""Adapter for the pinned SIEVE text loop. Persist the original proposal separately."""
from __future__ import annotations

import json
import re

from .controller import Decision, Proposal, Turn, decide


def query_of(args):
    query = args.get("query") or args.get("q") or ""
    if isinstance(query, list):
        query = next((q for q in query if q), "")
    return str(query).strip()


def parse_proposal(raw, parser, tag):
    call = parser(raw)
    if call:
        name, args = call
        if name == "search_" + tag:
            return Proposal("search", query_of(args))
        if name == "fetch_" + tag and type(args.get("rank")) is int:
            return Proposal("fetch", rank=args["rank"], section=str(args.get("section", "")))
        return Proposal("unparsed")
    match = re.fullmatch(r"\s*<answer>(.*?)</answer>\s*", raw or "", re.S)
    return Proposal("answer", match[1].strip()) if match else Proposal("unparsed")


def visible(history):
    return [Turn(step.name, step.observation, query_of(step.args) if step.name.startswith("search") else "")
            for step in history]


class ReadOnce:
    """One per question. No corpus or answer key is passed to the decision function."""

    def __init__(self, base, parser, log, *, tag="s", mode="observe", max_steps=100):
        if mode not in {"off", "observe", "apply"} or tag not in {"s", "bqldos", "bqlds"}:
            raise ValueError("Unsupported mode or SIEVE tool set")
        self._base = base
        self._parser = parser
        self._log = log
        self._tag = tag
        self._mode = mode
        self._max_steps = max_steps
        self._changed = False
        self._calls = 0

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
        if self._mode == "off":
            return raw
        if self._changed or self._calls >= self._max_steps or (history and history[-1].name == "budget"):
            return raw
        proposed = parse_proposal(raw, self._parser, self._tag)
        if getattr(self._base, "last_finish_reason", None) == "length":
            result = Decision(False, "truncated")
        else:
            result = decide(task.query, visible(history), proposed, steps_left=self._max_steps - self._calls + 1)
        execute = self._mode == "apply" and result.change
        action = raw
        if execute:
            args = {"rank": result.rank, "section": result.section}
            tool = {"name": "fetch_" + self._tag, "arguments": args}
            action = "<tool_call>" + json.dumps(tool, ensure_ascii=False) + "</tool_call>"
            self._changed = True
        self._log(self._calls, proposed, result, raw, action)
        return action
