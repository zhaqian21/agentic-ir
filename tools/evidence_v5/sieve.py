"""One-question adapters for the real SIEVE loop and an offline fixed-action tape."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from tools.evidence_v4.fast import fast_episode
from tools.evidence_v4.sieve import episode as replay_episode
from tools.sieve_arguments import repair_searches
from .repeat import Guard
from .view import Options, View


def one_document(lookup):
    """Bind the pinned body fetch to a singleton, leaving the main listing untouched."""
    from agent_search.tools.base import EpisodeState
    from agent_search.tools.fetch.tool import Fetch

    def read(doc):
        unit = lookup[doc]
        if unit.doc_id != doc:
            raise ValueError("Mismatched corpus lookup")
        state = EpisodeState(last_hits=[doc])
        fetch = Fetch(name="fetch_s").bind(state, (unit,), {doc: unit}, {})
        return fetch.run({"rank": 1, "section": "body"})

    return read


@dataclass(frozen=True)
class Session:
    run: object
    workspace: object
    view: View

    @property
    def policy(self):
        return self.run.policy

    def stats(self):
        guard = self.workspace
        return dict(view=self.view.stats(),
                    guard=dict(guard.stats) if isinstance(guard, Guard) else {},
                    v4=self.run.stats() if hasattr(self.run, "stats") else {})


@contextmanager
def episode(base, workspace, question, *, options=Options(), max_steps=100,
            record=lambda event: None, repaired=None, tape_reader=None):
    """Use session.policy AND session.workspace in run_episode.

    Supplying tape_reader switches only the underlying V4 execution to compact
    replay. The caller then supplies recorded observations and a one-doc fetch.
    """
    from agent_search.tokens import count_tokens
    from agent_search.tools.budgets import SNIPPET_TOKENS

    reader = tape_reader if tape_reader is not None else one_document(workspace["fetch_s"].ubyid)
    view = View(question, reader, count_tokens, SNIPPET_TOKENS, options)
    wrapped = Guard(workspace, view.count, view.width) if options.repeat else workspace
    params = dict(max_steps=max_steps, record=record)
    scope = (replay_episode(base, workspace, variant="compact", **params)
             if tape_reader is not None else fast_episode(base, workspace, **params))
    with repair_searches(base, record=repaired), scope as run:
        packed = base.build_messages

        def messages(task, history, ctx_tokens=None):
            if task.query != question:
                raise ValueError("Create a new session for each task")
            original = packed(task, history, ctx_tokens=ctx_tokens)
            limit = base.ctx_tokens if ctx_tokens is None else ctx_tokens
            return view.messages(original, history, ctx_tokens=limit)

        try:
            base.build_messages = messages
            yield Session(run, wrapped, view)
        finally:
            base.build_messages = packed
