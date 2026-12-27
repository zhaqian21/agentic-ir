"""Recompute the paired descriptive statistics from the public numeric tables."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
ARMS = ("v4", "select", "read", "repeat", "v5", "no_select", "no_read", "no_repeat")


def load(file, cohort):
    with (ROOT / file).open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["cohort"] == cohort:
                yield {k: v if k in ("arm", "cohort") else float(v) if k.endswith("_ms") else int(v)
                       for k, v in row.items()}


def totals(rows, *keys):
    return {k: round(sum(r[k] for r in rows), 6) for k in keys}


def paired(rows, arm):
    base = [r["v4"] for r in rows]
    view = [r[arm] for r in rows]
    out = totals(view, "input", "increment", "literal", "supported", "used_docs", "used_gold",
                 "changed", "tail")
    out["questions"] = len(rows)
    out["changed_questions"] = sum(b["changed"] > 0 for b in view)
    out["source_identical_complete"] = sum(not b["source_changes"] and not r["partial"]
                                           for r, b in zip(rows, view))
    for key in ("input", "increment"):
        out["saved_pct_" + key] = round(100 * (1 - out[key] / sum(a[key] for a in base)), 4)
    for key in ("input", "literal", "supported", "used_gold"):
        change = [(a[key] - b[key]) * (1 if key == "input" else -1) for a, b in zip(base, view)]
        out["better_worse_equal_" + key] = [sum(c > 0 for c in change), sum(c < 0 for c in change),
                                           change.count(0)]
    out["read_coverage_pct"] = round(100 * mean(b["used_gold"] / r["gold"]
                                               for r, b in zip(rows, view)), 4)
    ratios = [100 * (1 - b["input"] / a["input"]) for a, b in zip(base, view)]
    out["mean_saved_pct"], out["median_saved_pct"] = round(mean(ratios), 4), round(median(ratios), 4)
    return out


def sensitivity(rows, arm):
    ranked = sorted(rows, key=lambda r: r["v4"]["input"] - r[arm]["input"], reverse=True)
    return {f"excluding_largest_{k}": paired(ranked[k:], arm)["saved_pct_input"] for k in (1, 3, 5)}


def cluster_interval(rows, arm, draws=20000):
    """Descriptive percentile resampling of groups sharing original subquestions."""
    rng = Random(42)
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    pool = []
    for group in groups.values():
        total = sum(r["v4"]["input"] for r in group)
        saved = total - sum(r[arm]["input"] for r in group)
        delta = sum(r[arm]["literal"] - r["v4"]["literal"] for r in group)
        pool.append((total, saved, delta, len(group)))
    inputs, literals = [], []
    for _ in range(draws):
        total, saved, delta, n = map(sum, zip(*rng.choices(pool, k=len(pool))))
        inputs.append(100 * saved / total)
        literals.append(100 * delta / n)

    def interval(data):
        data.sort()
        return [round(data[draws // 40], 3), round(data[-draws // 40 - 1], 3)]
    return dict(groups=len(pool), saved_pct=interval(inputs), literal_delta_pp=interval(literals))


def summarize(cohort):
    paths = list(load("paths.csv", cohort))
    arms = list(load("components.csv", cohort))
    assert len(paths) == (100 if cohort == "old100" else 6)
    assert len(arms) == len(paths) * len(ARMS)
    assert [r["num"] for r in paths] == list(range(1, len(paths) + 1))
    for row in paths:
        row["repeat_refs"] = row.pop("repeat")
    for b in arms:
        row = paths[b["num"] - 1]
        assert b["arm"] in ARMS and b["arm"] not in row
        row[b["arm"]] = b
        assert 0 <= b["used_gold"] <= row["gold"]
        assert 0 <= b["supported"] <= b["literal"] <= 1
        assert bool(b["earliest"]) == bool(b["literal"])
        assert bool(b["earliest_support"]) == bool(b["supported"])
    for r in paths:
        assert r["probes"] in (0, 1) and 0 <= r["shown_gold"] <= r["shown"] <= r["probes"]
        assert r["changed"] == r["v5"]["changed"]
        assert r["v4"]["input"] - r["v5"]["input"] == r["rerun_v4"] - r["rerun_v5"]
        assert r["v4"]["literal"] == r["repeat"]["literal"]
        for arm in ("select", "read", "repeat"):
            assert (r["v5"]["input"] - r["no_" + arm]["input"]
                    == r[arm]["input"] - r["v4"]["input"])
    counts = totals(paths, "calls", "searches", "fetches", "partial", "gold", "top10_gold",
                    "focus", "long", "diagnostic", "repeat_refs", "reject_skip", "listing_skip",
                    "probes", "shown", "probe_gold", "shown_gold", "scanned", "later_opened",
                    "extra_matches", "extra_supported", "v4_ms", "v5_ms", "rankings", "drift",
                    "rerun_v4", "rerun_v5")
    counts["recall10_pct"] = round(100 * mean(r["top10_gold"] / r["gold"] for r in paths), 4)
    result = dict(counters=counts, arms={a: paired(paths, a) for a in ARMS})
    if cohort == "old100":
        result["sensitivity"] = {a: sensitivity(paths, a) for a in ("v5", "repeat", "no_select")}
        result["intervals"] = {a: cluster_interval(paths, a) for a in ("v5", "repeat", "no_select")}
        for label, subset in [("complete", [r for r in paths if not r["partial"]]),
                              *((str(h), [r for r in paths if r["hop"] == h]) for h in [2, 3, 4])]:
            result[label] = {a: paired(subset, a) for a in ("v4", "v5")}
    return result


def report():
    return {name: summarize(name) for name in ("old100", "dev6")}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
