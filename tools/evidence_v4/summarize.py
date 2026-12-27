"""Recompute public V4 results from anonymous counters. Python 3.11 standard library."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent / "numbers"


def load(name, group):
    with (HERE / name).open(encoding="utf8", newline="") as src:
        data = list(csv.DictReader(src))
    return [{k: v if k == group else int(v) for k, v in row.items()} for row in data]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def reduction(a, b):
    return round((a-b) * 100 / a, 2) if a else None


def sums(rows):
    return {k: sum(r[k] for r in rows) for k, x in rows[0].items() if isinstance(x, int)}


def unique(rows, expected, key):
    check(len(rows) == len(expected) and {key(r) for r in rows} == expected,
          "Incomplete panel or duplicated record")


def prompt_summary(rows):
    for r in rows:
        check(0 < r["packed"] <= r["input"] and 0 <= r["new_packed"] <= r["new"],
              "Unexpected input growth")
        check(0 <= r["first"] <= r["calls"] and
              (r["first"] > 0) == (r["packed"] < r["input"]) == (r["changed_calls"] > 0),
              "Inconsistent prompt change")
        check(0 <= r["changed_calls"] <= r["calls"] and r["checked"] >= r["changed_calls"],
              "Unverified prompt change")
    totals = sums(rows)
    a, b = totals["input"], totals["packed"]
    loo = [reduction(a-r["input"], b-r["packed"]) for r in rows] if len(rows) > 1 else []
    share = max(r["input"] - r["packed"] for r in rows)
    return dict(n=len(rows), changed=sum(r["first"] > 0 for r in rows),
                calls=totals["calls"], changed_calls=totals["changed_calls"],
                checked=totals["checked"], cards=totals["cards"], reads=totals["reads"],
                input=a, packed=b, percent=reduction(a, b),
                new=totals["new"], new_packed=totals["new_packed"],
                new_percent=reduction(totals["new"], totals["new_packed"]),
                median_percent=round(median(100 * (r["input"] - r["packed"]) / r["input"]
                                            for r in rows), 2),
                largest_share_percent=round(100*share/(a-b), 2) if a > b else None,
                leave_one_out=[min(loo), max(loo)] if loo else [])


def timed_summary(rows):
    unique(rows, {(rep, i) for rep in (1, 2) for i in range(1, 101)}, lambda r: (r["rep"], r["i"]))
    by_rep = [{r["i"]: r for r in rows if r["rep"] == p} for p in (1, 2)]
    for i, first in by_rep[0].items():
        second = by_rep[1][i]
        check(first["first"] + second["first"] == 1, "Missing crossover")
        for row in (first, second):
            check(row["different"] == 0, "Tool output or ranking changed")
            check(row["base_search_ns"] >= 0 and row["opt_search_ns"] >= 0,
                  "Invalid search latency")
        invariant = [k for k in first if not k.endswith("_ns") and k not in ("first", "rep")]
        check(all(first[k] == second[k] for k in invariant), "Non-reproducible counts")
    a = sums(list(by_rep[0].values()))
    calls = sum(a[key] for key in ("exact_hits", "soft_hits", "exact_misses", "soft_misses"))
    actual = a["exact_misses"] + a["soft_misses"]
    parts = [sums(list(d.values())) for d in by_rep]
    base, opt = (sum(p[key] for p in parts) / 2e9 for key in ("base_search_ns", "opt_search_ns"))
    pairs = [(sum(d[i]["base_search_ns"] for d in by_rep) / 2e9,
              sum(d[i]["opt_search_ns"] for d in by_rep) / 2e9) for i in by_rep[0]]
    faster = sum(x > y for x, y in pairs)
    check(base > 0 and opt > 0, "Missing timings")
    loo = [(base-x)/(opt-y) for x, y in pairs if opt > y]
    return dict(search=a["search"], fetch=a["fetch"], tool_errors=a["errors"],
                changed=a["different"], history_text_diffs=a["historic_text"],
                history_rank_diffs=a["historic_ranks"], history_top_diffs=a["historic_top"],
                rank_requests=calls, rank_executed=actual, rank_free=a["rank_free"],
                exact_hits=a["exact_hits"], soft_hits=a["soft_hits"],
                explanations_skipped=a["skipped"], cards_reused=a["reused"],
                cards_prepared=a["prepared"], base_seconds=round(base, 3),
                optimized_seconds=round(opt, 3), speedup=round(base/opt, 2),
                time_saved_percent=reduction(base, opt), faster_questions=faster,
                leave_one_out_speedup=[round(min(loo), 2), round(max(loo), 2)] if loo else [],
                rounds_s=[[round(p[k]/1e9, 3) for k in ("base_search_ns", "opt_search_ns")]
                          for p in parts])


def render_time(rows):
    unique(rows, {(rep, i) for rep in (1, 2) for i in range(1, 101)}, lambda r: (r["rep"], r["i"]))
    first = {r["i"]: r for r in rows if r["rep"] == 1}
    for row in rows:
        check(row["v3_ns"] > 0 and row["compact_ns"] > 0, "Missing prompt time")
        if row["rep"] == 2:
            other = first[row["i"]]
            check(row["first"] + other["first"] == 1 and row["calls"] == other["calls"],
                  "Unmatched prompt rendering")
    total = sums(rows)
    a, b = total["v3_ns"] / 2e9, total["compact_ns"] / 2e9
    return dict(v3_s=round(a, 3), compact_s=round(b, 3), overhead_s=round(b-a, 3))


def report():
    prompts = load("prompt.csv", "arm")
    arms = ("v3", "bm25", "bge", "fused")
    unique(prompts, {(a, i) for a in arms for i in range(1, 101)}, lambda r: (r["arm"], r["i"]))
    costs = {a: prompt_summary([r for r in prompts if r["arm"] == a]) for a in arms}
    previous = load("previous-six.csv", "arm")
    unique(previous, set(range(1, 7)), lambda r: r["i"])
    check(all(r["arm"] == "old6" for r in previous), "Wrong supplemental panel")
    by_hop = {h: prompt_summary([r for r in prompts if r["arm"] == "v3" and r["hops"] == h])
              for h in (2, 3, 4)}
    check([x["n"] for x in by_hop.values()] == [34, 33, 33], "Wrong hop strata")
    times = load("timing.csv", "method")
    modes = ("cache", "scores", "full")
    check({r["method"] for r in times} == set(modes), "Wrong timing variants")
    timings = {m: timed_summary([r for r in times if r["method"] == m]) for m in modes}
    cpu = render_time(load("prompt-cpu.csv", None))
    return dict(prompts=costs, hops=by_hop, previous_six=prompt_summary(previous),
                tools=timings, build=cpu)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
