"""Paired offline tool benchmark for a locally available SIEVE trace."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns

from .fast import fast_episode
from .lucene import scores_only
from .sieve import episode


@contextmanager
def _bind(workspace, method):
    from agent_search.agent.policies import AgentPolicy

    base = AgentPolicy(None, "offline tool replay")
    if method == "full":
        with fast_episode(base, workspace) as session:
            yield session.run.ranking, session.stats
        return
    if method not in ("v3", "cache", "scores"):
        raise ValueError("Unknown timing variant")
    with ExitStack() as stack:
        info = stack.enter_context(scores_only(workspace)) if method == "scores" else None
        variant = "v3" if method == "v3" else "cache"
        run = stack.enter_context(episode(base, workspace, variant=variant))

        def stats():
            totals = run.ranking.stats() if run.ranking else {}
            if info:
                totals["skipped_explanations"] = info.skipped
            return totals

        yield run.ranking, stats


def _measure(workspace, steps, method):
    totals, outputs = Counter(), []
    with _bind(workspace, method) as (cache, stats):
        for step in steps:
            name = step["action"]
            if name not in ("search_s", "fetch_s"):
                continue
            kind = name[:-2]
            if cache:
                before = cache.stats()
            start = perf_counter_ns()
            text = workspace.run(name, step["args"])
            totals[kind + "_ns"] += perf_counter_ns() - start
            totals[kind] += 1
            ranks = tuple(workspace.last_hits) if kind == "search" else ()
            outputs.append((text, ranks))
            totals["historic_text"] += int(step["observation"] != text)
            totals["errors"] += int(text.startswith("ERROR:"))
            if kind == "search":
                totals["historic_ranks"] += int(tuple(step["hit_ids"]) != ranks)
                if cache:
                    delta = Counter(cache.stats()) - Counter(before)
                    if (delta["exact_hits"] + delta["soft_hits"]
                            and not delta["exact_misses"] + delta["soft_misses"]):
                        totals["rank_free"] += 1
        totals.update(stats())
    return dict(totals), outputs, tuple(workspace.surfaced)


def pair(build, steps, *, method="full", optimized_first=False):
    """build() makes a fresh toolbox over an already opened, fixed Lucene index.

    Call twice with opposite orders for each question. Returns no prompt text,
    document ids or tool outputs. Original model calls and answer scores are
    deliberately outside the timed region.
    """
    steps = tuple(steps)
    if method not in ("cache", "scores", "full"):
        raise ValueError("Unknown timing variant")
    order = (method, "v3") if optimized_first else ("v3", method)
    results = {key: _measure(build(), steps, key) for key in order}
    if results["v3"][1:] != results[method][1:]:
        raise ValueError("V4 changed a tool result, ranking or the order of surfaced documents")
    return {key: value[0] for key, value in results.items()}
