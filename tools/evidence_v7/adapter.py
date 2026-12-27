"""Adapter for a closed SIEVE episode. No scoring data enters the review path."""
from __future__ import annotations

from hashlib import sha256
import json

from .review import Passage, request


def fingerprint(obj):
    encoded = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256(encoded.encode("utf8")).hexdigest()


def visible_passages(messages, steps_before_answer, fragments):
    """Align actual visible turns to the suffix of actions, excluding dropped history.

    Supply the same SIEVE response parser used for digest verification. It yields
    (doc, kind, text) objects from a single tool response, not a query echo.
    """
    history = list(steps_before_answer)
    count, odd = divmod(len(messages) - 2, 2)
    if odd or not 0 <= count <= len(history) or [m["role"] for m in messages[:2]] != ["system", "user"]:
        raise ValueError("Invalid SIEVE prefix")
    result = []
    for step, assistant, obs in zip(history[len(history)-count:], messages[2::2],
                                    messages[3::2], strict=True):
        if assistant["role"] != "assistant" or obs["role"] != "user":
            raise ValueError("Misaligned SIEVE roles")
        if step.name not in ("search_s", "fetch_s"):
            continue
        for item in fragments(step.name, obs["content"]):
            if item.kind in ("title", "snippet", "fetch", "extra") and item.doc and item.text.strip():
                result.append(Passage(item.doc, item.kind, item.text))
    return tuple(result)


def fork(messages, draft):
    """One extra instruction per branch. Neither branch sees the other response."""
    b = request(messages, draft, "plain")
    c = request(messages, draft, "relation")
    if b[:-1] != c[:-1] or b[-1] == c[-1]:
        raise ValueError("Invalid paired requests")
    return fingerprint(b[:-1]), {"plain": b, "relation": c}
