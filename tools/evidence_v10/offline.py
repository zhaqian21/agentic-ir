"""Adapters for replay without a model client. No oracle, score or dataset ID inputs."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from .blind import Reply
from .review import run


def request_digest(model, messages, limit):
    """The archived blind call has no stop sequence. Model options must be held fixed."""
    packet = [model, messages, limit, None]
    return hashlib.sha256(json.dumps(packet, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Receipt:
    model: str
    digest: str
    text: str
    finish: str


def rerank(question, draft, passages, previous, model, first, lookup, *, fast=True):
    """The only reusable generation is the blind request with this exact digest."""
    used = False

    def archived(messages, limit):
        nonlocal used
        if used or first is None or first.model != model:
            raise ValueError("Missing or reused independent generation")
        if request_digest(model, messages, limit) != first.digest:
            raise ValueError("Request changed")
        used = True
        return Reply(first.text, first.finish)

    decision = run(question, draft, passages, previous, archived, lookup, fast=fast)
    return decision, used


def replay_until_stop(controller, turns):
    """Read the stream lazily. Do not access any later observation, answer or request."""
    for turn in turns:
        proposal = controller.advance(turn)
        if controller.closed:
            return proposal
    return None


def route(stop, reranker):
    """For a changed path return only the fresh request, or the forced empty answer.

    For unchanged drafts reranker() returns the decision for the fixed, complete draft.
    None indicates an unknown final answer. Empty strings, including failures, are scored.
    """
    if stop is not None:
        return (None, stop.messages) if stop.messages else ("", ())
    decision = reranker()
    return (None, decision.ticket) if decision.ticket else (decision.answer, ())
