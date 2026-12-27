"""One instance per SIEVE episode, wrapping the existing text policy."""
from __future__ import annotations

from dataclasses import dataclass
import json

from .context import nominate
from .model import Decision, Model


@dataclass(frozen=True)
class Review:
    change: bool
    reason: str
    rank: int
    section: str
    doc: str
    prediction: Decision | None


def first_nomination(question, history, raw, parser, tag, steps_left):
    from evidence_controller.adapter import parse_proposal, visible

    parsed = parse_proposal(raw, parser, tag)
    if parsed.kind not in {"search", "answer", "fetch"}:
        return None
    return nominate(question, visible(history), parsed, steps_left)


class GainPolicy:
    """Accept or decline the first v1 proposal. Preserve the original text on a veto."""

    def __init__(self, base, parser, record, *, model=None, tag="s", mode="observe", max_steps=100):
        if tag not in {"s", "bqldos", "bqlds"} or mode not in {"off", "observe", "apply"}:
            raise ValueError("Unsupported SIEVE policy")
        self._base = base
        self._parse = parser
        self._record = record
        self._model = Model.load() if model is None and mode != "off" else model
        self._tag = tag
        self._mode = mode
        self._limit = max_steps
        self._calls = 0
        self._reviewed = False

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
        if (self._mode == "off" or self._reviewed or self._calls >= self._limit
                or (history and history[-1].name == "budget")
                or getattr(self._base, "last_finish_reason", None) == "length"):
            return raw
        nominee = first_nomination(task.query, history, raw, self._parse, self._tag,
                                   self._limit - self._calls + 1)
        if nominee is None:
            return raw
        self._reviewed = True
        choice, x = nominee
        prediction = self._model.decide(x) if x is not None else None
        change = prediction is not None and prediction.change
        result = Review(change, prediction.reason if prediction else "preserve",
                        choice.rank, choice.section, choice.doc, prediction)
        executed = raw
        if change and self._mode == "apply":
            tool = {"name": "fetch_" + self._tag,
                    "arguments": {"rank": choice.rank, "section": choice.section}}
            executed = "<tool_call>" + json.dumps(tool, ensure_ascii=False) + "</tool_call>"
        self._record(self._calls, result, raw, executed)
        return executed
