"""Read-only, per-call audit of SIEVE JSONL trajectories. Never executes a tool."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .repair import normalize


def inspect_steps(steps, parse, *, tool="search_s"):
    """Return anonymous counts and the first changed step (one-based, 0 if absent).

    Each call is considered in isolation. Only the first change in an episode
    can be evaluated without collecting a fresh continuation.
    """
    counts = Counter(episodes=1, turns=0, searches=0, empty=0, repaired_empty=0,
                     unresolved_empty=0, other_changes=0, affected=0)
    first = 0
    budget = False
    for n, step in enumerate(steps, 1):
        action = step["action"]
        if action == "budget":
            budget = True
            continue
        counts["turns"] += 1
        counts["searches"] += int(action == tool)
        empty = action == tool and step["observation"] == "empty query"
        counts["empty"] += int(empty)
        raw = step["raw_output"]
        eligible = not budget and step.get("finish_reason") != "length"
        changed = eligible and normalize(raw, parse, tool=tool) != raw
        if changed:
            first = first or n
            counts["repaired_empty" if empty else "other_changes"] += 1
        elif empty:
            counts["unresolved_empty"] += 1
    counts["affected"] = int(bool(first))
    return dict(counts), first


def main():
    from agent_search.agent.actions import parse_tool_call
    from agent_search.agent.call_formats import parse_alternate

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rows", type=Path)
    cli.add_argument("--tool", default="search_s",
                     choices=("search_s", "search_bqldos", "search_bqlds"))
    args = cli.parse_args()

    def parse(raw):
        return parse_tool_call(raw) or parse_alternate(raw)

    totals = Counter()
    with args.rows.open(encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                counts, _ = inspect_steps(row["trajectory"], parse, tool=args.tool)
                totals.update(counts)
    print(json.dumps(dict(totals), sort_keys=True))


if __name__ == "__main__":
    main()
