"""Replay private, pre-controller generations. Never request or invent a continuation."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json

from tools.evidence_v4.sieve import episode as baseline
from tools.evidence_v4.fast import fast_episode
from tools.sieve_arguments import repair_searches
from .sieve import episode
from .view import Options

ARMS = {
    "select": Options(True, False, False),
    "read": Options(False, True, False),
    "repeat": Options(False, False, True),
    "v5": Options(),
}

# Post-hoc factorial diagnostics only. The locked controller already exposed all
# three switches. Keep these separate from the five original comparisons.
DIAGNOSTICS = {
    "no_select": Options(False, True, True),
    "no_read": Options(True, False, True),
    "no_repeat": Options(True, True, False),
}


@dataclass(frozen=True)
class Case:
    question: str
    steps: list[dict]
    # One-based call number -> generated text before any controller edits.
    proposals: dict[int, str]
    user_template: str | None = None
    partial: bool = False


class EndOfTape(Exception):
    pass


class Tape:
    tools = ("search_s", "fetch_s")

    def __init__(self, case):
        self.case = case
        self.last_hits = []
        self.last_finish_reason = None
        self.prompts, self.steps, self.usage = [], [], []
        self.dispatches = []
        self.pending = None

    def __call__(self, messages, **options):
        pos = len(self.prompts)
        if pos == len(self.case.steps) and self.case.partial:
            self.pending = messages
            raise EndOfTape()
        t = self.case.steps[pos]
        self.prompts.append(messages)
        self.usage.append((t["prompt_tokens"], t["completion_tokens"], 0))
        self.last_finish_reason = t.get("finish_reason")
        return self.case.proposals.get(pos + 1, t["raw_output"])

    def run(self, name, args):
        t = self.case.steps[len(self.prompts) - 1]
        if (name, args) != (t["action"], t["args"]):
            raise ValueError("Unexpected action in fixed replay")
        self.dispatches.append(name)
        if name == "search_s":
            self.last_hits = list(t["hit_ids"])
        return t["observation"]

    def record(self, step, box, strict):
        ref = self.case.steps[len(self.steps)]
        if (step.name, step.args, step.raw_output) != (ref["action"], ref["args"], ref["raw_output"]):
            raise ValueError("Controller or recorded proposal mismatch")
        step.hit_ids = list(box.last_hits) if step.name == "search_s" else []
        if strict and (step.observation, step.hit_ids) != (ref["observation"], ref["hit_ids"]):
            raise ValueError("Changed raw observation or rank state")
        step.read_ids = ref.get("read_ids", []) if strict else []
        self.steps.append(step)


def digest(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def replay(case, arm, *, reader=None, workspace=None, max_steps=100):
    """Supply either a body reader for the recorded tape or a fresh pinned BM25 box."""
    from agent_search.agent.loop import Task, run_episode
    from agent_search.agent.policies import AgentPolicy
    from agent_search.strategies.conditions import get_condition
    from agent_search.tokens import count_tokens

    if (reader is None) == (workspace is None):
        raise ValueError("Choose exactly one execution mode")
    c = get_condition("research_snip")
    tape = Tape(case)
    base = AgentPolicy(tape, c.render("wiki"), user_template=case.user_template,
                       system_verbatim=c.task.prompt_verbatim)
    box = tape if workspace is None else workspace
    repairs, choices = [], []
    with ExitStack() as stack:
        if arm in ("v3", "v4"):
            stack.enter_context(repair_searches(base, record=repairs.append))
            if workspace is not None and arm == "v4":
                scope = fast_episode(base, box, max_steps=max_steps, record=choices.append)
            else:
                scope = baseline(base, box, variant="v3" if arm == "v3" else "compact",
                                 max_steps=max_steps, record=choices.append)
            session = stack.enter_context(scope)
        else:
            session = stack.enter_context(episode(
                base, box, case.question, tape_reader=reader, max_steps=max_steps,
                options={**ARMS, **DIAGNOSTICS}[arm], record=choices.append, repaired=repairs.append))
            box = session.workspace
        try:
            trajectory = run_episode(
                session.policy, Task("q", case.question), box, [], max_steps=max_steps,
                usage_fn=lambda: tape.usage, domain="general", terminal="answer",
                on_step=lambda s: tape.record(s, box, workspace is None))
        except EndOfTape:
            if not case.partial:
                raise
            trajectory = None
        if len(tape.prompts) != len(case.steps) or len(tape.steps) != len(case.steps):
            raise ValueError("Incomplete replay")
        if (trajectory is None) != case.partial:
            raise ValueError("Incorrect end of recording")
        if arm in ARMS or arm in DIAGNOSTICS:
            tape.audit = session.stats()
            tape.edits = tuple(session.view.events)
        else:
            tape.audit = dict(view={}, guard={}, v4=session.stats() if hasattr(session, "stats") else {})
            tape.edits = ()
    if {"build_messages", "propose"} & vars(base).keys():
        raise RuntimeError("Episode cleanup failed")
    tape.repairs, tape.choices, tape.trajectory = repairs, choices, trajectory
    count = lru_cache(maxsize=512)(count_tokens)
    tape.lengths = [sum(count(m["content"]) for m in p) for p in tape.prompts]
    tape.hashes = [digest(p) for p in tape.prompts]
    tape.tail = sum(count(m["content"]) for m in tape.pending) if tape.pending else 0
    return tape
