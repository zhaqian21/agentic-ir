"""Offline execution only. Never continue an old answer beyond an unobserved request."""
from __future__ import annotations

from dataclasses import dataclass
from .sieve import EvidencePolicy, Event


class _Unknown(Exception):
    pass


@dataclass(frozen=True)
class Route:
    branch: str
    known: bool
    steps: int
    events: tuple[Event, ...]


class _Tape:
    def __init__(self, tag, steps):
        self.tools = ("search_" + tag, "fetch_" + tag)
        self.trace = steps
        self.usage = []
        self.last_finish_reason = None
        self.active = None
        self.checked = 0

    def propose(self, task, history):
        if len(history) != self.checked or self.checked >= len(self.trace):
            raise ValueError("Missing or mismatched prefix")
        step = self.active = self.trace[self.checked]
        if step["action"] == "budget":
            raise ValueError("Unexpected budget nudge")
        self.last_finish_reason = step.get("finish_reason")
        self.usage.append((step["prompt_tokens"], step["completion_tokens"], 0))
        return step["raw_output"]

    def run(self, name, args):
        if (name, args) != (self.active["action"], self.active["args"]):
            raise ValueError("Attempted to attach an observation to a different action")
        return self.active["observation"]

    def verify(self, step):
        saved = self.trace[self.checked]
        if (step.name, step.args, step.raw_output, step.observation) != tuple(
                saved[k] for k in ("action", "args", "raw_output", "observation")):
            raise ValueError("Inconsistent replay")
        self.checked += 1


def check_branch(original, read, pos, event):
    """Reject mismatched earlier messages, tool observations, or a different read."""
    if not (0 <= pos < min(len(original), len(read))) or event.call != pos + 1:
        raise ValueError("No read at the requested position")
    keys = ("action", "args", "raw_output", "observation", "hit_ids", "read_ids",
            "prompt_tokens", "completion_tokens", "finish_reason")
    for i in range(pos):
        if any(original[i].get(k) != read[i].get(k) for k in keys):
            raise ValueError("Different pre-intervention history")
    if (original[pos]["raw_output"] != event.proposed or read[pos]["raw_output"] != event.replacement
            or any(original[pos].get(k) != read[pos].get(k) for k in keys[-3:])):
        raise ValueError("Unmatched proposal or intervention")


def replay(question, original, read=None, *, tag="s", variant="full", observe_only=False):
    """Run a recorded loop with strings and tool steps only. Never pass endpoint annotations."""
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate
    from agent_search.agent.loop import Task, run_episode

    tape = _Tape(tag, original)
    events = []
    branch = "original"

    def record(event):
        nonlocal branch
        if tape.checked + 1 != event.call or event.proposed != tape.active["raw_output"]:
            raise ValueError("Unexpected proposal")
        events.append(event)
        if observe_only or event.review.action == "keep":
            return
        if event.review.action == "redirect" or read is None:
            raise _Unknown()
        if branch != "original" or event.review.action != "read":
            raise ValueError("Unexpected branch")
        check_branch(original, read, tape.checked, event)
        branch = "read"
        tape.trace = read
        tape.active = read[tape.checked]

    policy = EvidencePolicy(tape, lambda raw: parse_tool_call(raw) or parse_alternate(raw), record,
                            tag=tag, mode="observe" if observe_only else "apply", variant=variant)
    try:
        out = run_episode(policy, Task("opaque", question), tape, [], max_steps=100, domain="general",
                          usage_fn=lambda: tape.usage, terminal="answer", on_step=tape.verify)
    except _Unknown:
        return Route(branch, False, tape.checked, tuple(events))
    if (tape.checked != len(tape.trace) or len(out.steps) != tape.checked
            or out.llm_calls != len(tape.usage)):
        raise ValueError("Incomplete replay")
    return Route(branch, True, tape.checked, tuple(events))
