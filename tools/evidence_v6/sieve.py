"""Scoped adapter shared between real SIEVE and fixed-action replay."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from tools.evidence_v3.sieve import search_args
from tools.evidence_v5.sieve import episode as previous, one_document
from tools.evidence_v5.view import Options as PreviousOptions
from .gain import Ledger
from .intent import Intents
from .reuse import Reuse
from .verify import check, evidence
from .view import Options, View


class Workspace:
    """Classify before dispatch. Only after a response is the gain observable."""
    def __init__(self, workspace, question, encoder, options):
        self.base = workspace
        self.intents = Intents(encoder)
        self.ledger = Ledger(question)
        self.reuse = Reuse(workspace)
        self.dispatch = self.reuse.run if options.memo else self.base.run
        self.gains = {}
        self.position = 0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __getitem__(self, name):
        return self.base[name]

    def run(self, name, args):
        pos = self.position
        parsed = search_args(args) if name == "search_s" else None
        if parsed:
            intent = self.intents.predict(pos, *parsed)
        text = self.dispatch(name, args)
        if parsed:
            self.gains[pos] = self.ledger.record(pos, intent, parsed[0], text, self.last_hits)
        elif name == "fetch_s":
            self.ledger.read(text)
        return text


@dataclass
class Session:
    run: object
    workspace: Workspace
    view: View
    last: tuple | None = None

    @property
    def policy(self):
        return self.run.policy

    def verify(self, final_answer):
        """Call on the completed trajectory before releasing the session."""
        if self.last is None:
            raise ValueError("No prompt was rendered")
        return check(self.view.question, final_answer, evidence(*self.last))

    def stats(self):
        audit = self.run.stats()
        return dict(audit, repeat=audit["view"], view=self.view.stats(),
                    memo=dict(self.workspace.reuse.stats))


@contextmanager
def episode(base, workspace, question, *, encoder, options=Options(), max_steps=100,
            record=lambda event: None, repaired=None, tape_reader=None):
    """Use BOTH session.policy and session.workspace. Create one session per task.

    For real retrieval use the pinned plain BM25 search_s / fetch_s toolbox.
    For fixed-action replay provide the original observations plus a single-doc
    reader. The caller supplies a local encoder, or None for lexical ablation.
    """
    from agent_search.tokens import count_tokens
    from agent_search.tools.budgets import SNIPPET_TOKENS
    if tape_reader is None:
        search = workspace["search_s"]
        if search.date_nudge or search.fill or search.coverage:
            raise ValueError("Requires the pinned plain SIEVE listing")
        reader = one_document(workspace["fetch_s"].ubyid)
    else:
        reader = tape_reader
    view = View(question, reader, count_tokens, SNIPPET_TOKENS, options)
    with previous(base, workspace, question, options=PreviousOptions(False, False, True),
                  max_steps=max_steps, record=record, repaired=repaired, tape_reader=tape_reader) as prev:
        box = Workspace(prev.workspace, question, encoder, options)
        session = Session(prev, box, view)
        build = base.build_messages

        def messages(task, history, ctx_tokens=None):
            original = build(task, history, ctx_tokens=ctx_tokens)
            box.position = len(history) + 1
            limit = base.ctx_tokens if ctx_tokens is None else ctx_tokens
            shown = view.messages(original, history, box.gains, limit)
            session.last = tuple(history), shown
            return shown

        try:
            base.build_messages = messages
            yield session
        finally:
            base.build_messages = build
