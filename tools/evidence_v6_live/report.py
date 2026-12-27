"""Recalculate the paired comparisons offline with the Python standard library."""
import csv
import json
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean, median

ARMS = ("v4", "v5", "v6")
SOURCE = Path(__file__).with_name("results.csv")
FIELDS = (
    "arm num hop overlap complete em f1 recall10 calls prompt cached miss output net "
    "searches dispatched skipped fetch direct fetch_reuse probes excerpts reads tools "
    "exact soft rank repairs redirects no_action forced coach "
    "visible supported review conflict missing linked new_docs old_new_text same_text "
    "no_cards search_errors read_errors retries bge_repeat bge_zero"
).split()


def load(path=SOURCE):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != FIELDS:
            raise ValueError("unexpected columns")
        return [{k: v if k == "arm" else float(v) if k in ("f1", "recall10") else int(v)
                 for k, v in row.items()} for row in rows]


def validate(records):
    groups = {arm: {} for arm in ARMS}
    for r in records:
        arm, n = r["arm"], r["num"]
        if arm not in groups or n in groups[arm]:
            raise ValueError("unexpected arm or duplicate pair")
        if any(v < 0 for k, v in r.items() if k != "arm"):
            raise ValueError("negative count")
        if not all((
            r["complete"] == 1, r["em"] in (0, 1), r["forced"] == 0,
            0 <= r["f1"] <= 1, 0 <= r["recall10"] <= 1,
            r["overlap"] <= r["hop"], r["supported"] <= r["visible"] <= 1,
            r["prompt"] == r["cached"] + r["miss"], r["net"] == r["miss"] + r["output"],
            r["calls"] == 1 + r["searches"] + r["fetch"] + r["no_action"],
            r["searches"] == r["skipped"] + r["dispatched"],
            r["searches"] == r["new_docs"] + r["old_new_text"] + r["same_text"] + r["no_cards"],
            r["search_errors"] <= r["no_cards"], r["read_errors"] <= r["fetch"],
            r["fetch"] == r["direct"] + r["fetch_reuse"], r["excerpts"] <= r["probes"] <= 1,
            r["reads"] == r["direct"] + r["probes"], r["tools"] == r["dispatched"] + r["reads"],
            r["rank"] == r["exact"] + r["soft"], r["bge_zero"] <= r["bge_repeat"],
            r["conflict"] + r["missing"] + r["linked"] <= 1, r["review"] in (0, 1)
        )):
            raise ValueError(f"bad counters for {arm} / {n}")
        groups[arm][n] = r
    if any(set(group) != set(range(1, 31)) for group in groups.values()):
        raise ValueError("incomplete pairs")
    for i in range(1, 31):
        if len({(g[i]["hop"], g[i]["overlap"]) for g in groups.values()}) != 1:
            raise ValueError("misaligned strata")
    if Counter(t["hop"] for t in groups["v4"].values()) != {2: 10, 3: 10, 4: 10}:
        raise ValueError("unbalanced strata")
    return groups


def summarize(rows):
    totals = {k: sum(r[k] for r in rows) for k in FIELDS[4:] if k not in ("f1", "recall10")}
    totals.update(n=len(rows), accuracy=totals["em"]/len(rows),
                  f1=mean(r["f1"] for r in rows), recall10=mean(r["recall10"] for r in rows),
                  cache_rate=totals["cached"]/totals["prompt"],
                  net_median=median(r["net"] for r in rows),
                  searches_median=median(r["dispatched"] for r in rows),
                  review_correct=sum(r["review"] * r["em"] for r in rows))
    return totals


def exact(a, b):
    """Two-sided exact McNemar test conditional on the number of discordances."""
    n = a + b
    return min(1., 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def compare(left, right):
    """Differences are right minus left on identical question numbers."""
    pairs = [(left[n], right[n]) for n in sorted(left)]
    wins = [a["num"] for a, b in pairs if b["em"] > a["em"]]
    losses = [a["num"] for a, b in pairs if b["em"] < a["em"]]
    contrast = dict(gained=wins, lost=losses, p_exact=exact(len(wins), len(losses)))
    for key in ("net", "dispatched", "tools"):
        diff = [b[key] - a[key] for a, b in pairs]
        contrast[key] = dict(delta=sum(diff), lower=sum(d < 0 for d in diff),
                             higher=sum(d > 0 for d in diff), equal=diff.count(0),
                             leave_one_out=[sum(diff) - max(diff), sum(diff) - min(diff)])
    return contrast


def report(records):
    groups = validate(records)
    sets = {"all": lambda r: True, "no_overlap": lambda r: r["overlap"] == 0,
            "overlap": lambda r: r["overlap"] > 0}
    sets.update({f"hop{h}": lambda r, h=h: r["hop"] == h for h in (2, 3, 4)})
    result = {name: {arm: summarize([g[i] for i in sorted(g) if take(g[i])])
                     for arm, g in groups.items()} for name, take in sets.items()}
    result["changes"] = {f"{b}-{a}": compare(groups[a], groups[b]) for a, b in combinations(ARMS, 2)}
    return result


if __name__ == "__main__":
    print(json.dumps(report(load()), indent=2, sort_keys=True))
