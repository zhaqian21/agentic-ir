"""Scoped integration for the pinned SIEVE loop. Supply one fresh policy and toolbox per task."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from tools.evidence_v3.sieve import EvidencePolicy

from .compact import Window
from .ranking import RankingCache


@dataclass(frozen=True)
class Session:
    policy: EvidencePolicy
    ranking: RankingCache | None


@contextmanager
def episode(base, workspace, *, variant="full", tag="s", max_steps=100,
            record=lambda event: None, count=None):
    """Run the unchanged V3 controller with optional per-episode execution optimizations."""
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate
    from agent_search.agent.policies import AgentPolicy
    from agent_search.tokens import count_tokens

    if variant not in ("v3", "cache", "compact", "full"):
        raise ValueError("Unsupported V4 variant")
    if type(base) is not AgentPolicy or base.calls or "build_messages" in vars(base):
        raise ValueError("Use a fresh upstream text-loop AgentPolicy per question")

    def parse(raw):
        return parse_tool_call(raw) or parse_alternate(raw)

    policy = EvidencePolicy(base, parse, record, tag=tag, max_steps=max_steps,
                            mode="apply", variant="full")
    cache = None
    if variant in ("cache", "full"):
        from agent_search.retrievers.lucene.adapters import LuceneBqlAdapter
        from agent_search.tools.search_bql.tool import SearchBql

        if tag != "s":
            raise ValueError("Use compact without ranking reuse for other retrievers")
        search = workspace["search_s"]
        if (type(search) is not SearchBql or search.ranking != "bm25"
                or type(search.ex) is not LuceneBqlAdapter or search.ex.dense is not None):
            raise ValueError("Ranking reuse requires the pinned plain Lucene BM25 adapter")
        original = search.engine
        cache = RankingCache(search.ex)

    compact = variant in ("compact", "full")
    if compact:
        window = Window(count or count_tokens, tag)
        build = base.build_messages

        def packed(task, history, ctx_tokens=None):
            messages = build(task, history, ctx_tokens=ctx_tokens)
            return window.messages(messages, history)

    # No class, shared engine, or upstream loop mutations. V3, fetch and the
    # evaluator keep seeing the full uncompressed observations and raw steps.
    try:
        if compact:
            base.build_messages = packed
        if cache is not None:
            search.engine = {**original, "bql": cache}
        yield Session(policy, cache)
    finally:
        if cache is not None:
            search.engine = original
        if compact:
            del base.build_messages
