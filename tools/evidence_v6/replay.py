"""Fixed recorded outputs only. No client, sampling, labels or inferred continuations."""
from __future__ import annotations

from functools import lru_cache

from tools.evidence_v5.replay import EndOfTape, Tape, digest
from .sieve import episode
from .view import Options


def replay(case, *, encoder, reader=None, workspace=None, options=Options(), max_steps=100):
    from agent_search.agent.loop import Task, run_episode
    from agent_search.agent.policies import AgentPolicy
    from agent_search.strategies.conditions import get_condition
    from agent_search.tokens import count_tokens

    if (reader is None) == (workspace is None):
        raise ValueError("Choose a single execution mode")
    tape = Tape(case)
    c = get_condition("research_snip")
    base = AgentPolicy(tape, c.render("wiki"), user_template=case.user_template,
                       system_verbatim=c.task.prompt_verbatim)
    tape.repairs, tape.choices = [], []
    ws = tape if workspace is None else workspace
    with episode(base, ws, case.question, encoder=encoder, tape_reader=reader,
                 options=options, max_steps=max_steps,
                 repaired=tape.repairs.append, record=tape.choices.append) as session:
        box = session.workspace

        # The upstream loop tolerates listener exceptions. Fail the audit explicitly.
        errors = []

        def capture(step):
            try:
                tape.record(step, box, workspace is None)
            except Exception as exc:
                errors.append(exc)

        try:
            t = run_episode(
                session.policy, Task("q", case.question), box, [], max_steps=max_steps,
                usage_fn=lambda: tape.usage, domain="general", terminal="answer", on_step=capture)
        except EndOfTape:
            if not case.partial:
                raise
            t = None
        if errors:
            raise errors[0]
        if len(tape.prompts) != len(case.steps) or len(tape.steps) != len(case.steps):
            raise ValueError("Incomplete replay")
        if (t is None) != case.partial:
            raise ValueError("Incorrect end of recording")
        tape.verdict = None if t is None else session.verify(t.final_answer)
        tape.gains = tuple(box.gains.values())
        tape.edits = tuple(session.run.view.events) + tuple(session.view.events)
        tape.trajectory, tape.audit = t, session.stats()
    if {"build_messages", "propose"} & vars(base).keys():
        raise RuntimeError("Episode cleanup failed")
    count = lru_cache(maxsize=512)(count_tokens)
    tape.lengths = [sum(count(m["content"]) for m in p) for p in tape.prompts]
    tape.hashes = [digest(p) for p in tape.prompts]
    tape.tail = sum(count(m["content"]) for m in tape.pending) if tape.pending else 0
    return tape
