"""Move a misplaced query into the existing search schema before controller review."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps

_TOOLS = frozenset(("search_s", "search_bqldos", "search_bqlds"))
_OPEN, _CLOSE = "<tool_call>", "</tool_call>"


@dataclass(frozen=True)
class Repair:
    """Local audit event. Both strings may contain private model output."""

    call: int
    original: str
    normalized: str


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON key")
    return obj


def _validate(tool, max_k):
    if tool not in _TOOLS:
        raise ValueError("Expected the active SIEVE search tool")
    if max_k is not None and (type(max_k) is not int or max_k < 1):
        raise ValueError("max_k must be a positive integer or None")


def normalize(raw, parse, *, tool="search_s", max_k=None):
    """Return the original text unless one fully specified search is recoverable.

    The caller supplies the same parser and search name used for dispatch.
    Explicit arguments, competing keys, mixed prose, malformed or partial
    JSON and multiple calls are left to the original parser.
    """
    _validate(tool, max_k)
    if not isinstance(raw, str):
        return raw

    body = raw.strip()
    tagged = body.startswith(_OPEN) and body.endswith(_CLOSE)
    if tagged:
        body = body[len(_OPEN):-len(_CLOSE)].strip()
    if not (body.startswith("{") and body.endswith("}")):
        return raw
    try:
        data = json.loads(body, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return raw
    if not isinstance(data, dict) or set(data) not in ({"name", "query"}, {"name", "query", "k"}):
        return raw
    query = data["query"]
    if data["name"] != tool or not isinstance(query, str) or not query.strip():
        return raw
    if any(tag in query.lower() for tag in (_OPEN, _CLOSE, "<tool_response>", "</tool_response>")):
        return raw
    try:
        query.encode("utf-8")
    except UnicodeEncodeError:
        return raw

    args = {"query": query}
    if "k" in data:
        k = data["k"]
        if type(k) is not int or k <= 0 or k > 2**31 - 1 or (max_k is not None and k > max_k):
            return raw
        args["k"] = k

    if parse(raw) != (tool, {}):
        return raw
    candidate = json.dumps({"name": tool, "arguments": args}, ensure_ascii=False, separators=(",", ":"))
    if tagged:
        candidate = _OPEN + candidate + _CLOSE
    return candidate if parse(candidate) == (tool, args) else raw


@contextmanager
def repair_searches(base, *, tool="search_s", record=None, max_k=None):
    """Bind one fresh AgentPolicy for one question. Retain its original last_raw.

    Install before V3/V4. Never replace shared generators, classes or toolboxes.
    The returned proposal is the normal loop input, so the controller, dispatch
    and the next turn's visible history agree about the executed action.
    """
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate
    from agent_search.agent.policies import AgentPolicy

    if type(base) is not AgentPolicy or base.calls or "propose" in vars(base):
        raise ValueError("Expected a fresh, unwrapped AgentPolicy")
    if record is not None and not callable(record):
        raise TypeError("record must be a callable or None")

    def parse(text):
        return parse_tool_call(text) or parse_alternate(text)

    # Validate configuration before the first generation.
    _validate(tool, max_k)
    original = base.propose

    @wraps(original)
    def propose(task, history):
        raw = original(task, history)
        if base.last_finish_reason == "length" or (history and history[-1].name == "budget"):
            return raw
        fixed = normalize(raw, parse, tool=tool, max_k=max_k)
        if record is not None and fixed != raw:
            record(Repair(base.calls, raw, fixed))
        return fixed

    base.propose = propose
    try:
        yield base
    finally:
        del base.propose
