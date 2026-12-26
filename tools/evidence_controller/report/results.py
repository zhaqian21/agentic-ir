"""Audit aggregate results from the two non-overlapping paired comparisons, offline."""
from __future__ import annotations

import argparse
import csv
import json
from math import comb
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]
ARMS = ("bm25", "policy")
FIELDS = ("num", "instance", "arm", "hops", "change_at", "em", "f1", "recall10", "calls",
          "prompt", "cached", "output", "net", "actual_net", "shared_calls", "shared_net", "search", "fetch")


def read_metrics(sample):
    with (HERE / (sample + ".csv")).open(encoding="utf-8", newline="") as inp:
        return list(csv.DictReader(inp))


def validate(data, sample):
    n = {"dev6": 6, "backtest100": 100}[sample]
    paired = {}
    positions = {}
    for row in data:
        if set(row) != set(FIELDS) or None in row.values():
            raise ValueError("Missing or unexpected metric")
        q, arm = row["instance"], row["arm"]
        r = {k: int(row[k]) for k in FIELDS if k not in {"instance", "arm", "f1", "recall10"}}
        if min(r.values()) < 0 or not 1 <= r["num"] <= n:
            raise ValueError("Invalid count or question number")
        if r["hops"] not in (2, 3, 4) or not q.startswith(f"musique_structured__{r['hops']}hop"):
            raise ValueError("Invalid hop stratum")
        r.update(f1=float(row["f1"]), recall10=float(row["recall10"]))
        if r["em"] not in (0, 1) or not 0 <= r["f1"] <= 1 or not 0 <= r["recall10"] <= 1:
            raise ValueError("Invalid score")
        if r["cached"] > r["prompt"] or r["net"] != r["prompt"] - r["cached"] + r["output"]:
            raise ValueError("Wrong uncached plus output total")
        if not 1 <= r["shared_calls"] <= r["calls"] <= 100 or r["shared_net"] > r["net"]:
            raise ValueError("Invalid prefix")
        if arm not in ARMS or arm in paired.setdefault(q, {}) or positions.setdefault(r["num"], q) != q:
            raise ValueError("Duplicate, unknown, or inconsistent pair")
        paired[q][arm] = r
    if len(paired) != n or len(positions) != n or set(positions.values()) != set(paired):
        raise ValueError("Missing questions or inconsistent IDs")
    for pair in paired.values():
        if set(pair) != set(ARMS):
            raise ValueError("Missing arm")
        a, b = (pair[k] for k in ARMS)
        for field in ["num", "change_at", "shared_calls", "shared_net"]:
            if a[field] != b[field]:
                raise ValueError("Mismatched prefix")
        if a["actual_net"] != (a["net"] if sample == "dev6" else 0):
            raise ValueError("Unexpected baseline debit")
        if b["actual_net"] != b["net"] - b["shared_net"]:
            raise ValueError("Prefix double counted")
        if b["change_at"]:
            if not (b["change_at"] == b["shared_calls"] < min(a["calls"], b["calls"])):
                raise ValueError("Invalid fork")
        elif (b["shared_calls"] != b["calls"] or b["net"] != b["shared_net"]
              or any(a[k] != b[k] for k in a if k != "actual_net")):
            raise ValueError("Unchanged path must match exactly")
    return [paired[positions[i]] for i in range(1, n + 1)]


def aggregate(records):
    sums = {k: sum(r[k] for r in records) for k in
            ["calls", "search", "fetch", "prompt", "cached", "output", "net", "actual_net"]}
    return {"n": len(records), "correct": sum(r["em"] for r in records),
            **{k: mean(r[k] for r in records) for k in ("em", "f1", "recall10")},
            **sums, "raw": sums["prompt"] + sums["output"]}


def read_audit(sample):
    with (HERE / "read-audit.csv").open(encoding="utf-8", newline="") as inp:
        rows = list(csv.DictReader(inp))
    if any(r["sample"] not in ("dev6", "backtest100") for r in rows):
        raise ValueError("Unexpected audit sample")
    return [r for r in rows if r["sample"] == sample]


def audit_reads(records, changed):
    """Use labels only after scoring. A nonempty page is not necessarily new evidence."""
    expected = {p["policy"]["num"]: p["policy"]["change_at"] for p in changed}
    stats = dict(n=0, nonempty=0, supporting_doc=0, nonempty_support=0, first_open_support=0)
    for r in records:
        if expected.pop(int(r["num"]), None) != int(r["change_at"]):
            raise ValueError("Unexpected or duplicate read")
        if not 1 <= int(r["rank"]) <= 5 or r["kind"] not in ("section", "intro", "infobox"):
            raise ValueError("Unexpected read target")
        body, support, prior = [int(r[k]) for k in ("nonempty", "supporting_doc", "opened_before")]
        if not {body, support, prior} <= {0, 1}:
            raise ValueError("Read flags must be binary")
        stats["n"] += 1
        stats["nonempty"] += body
        stats["supporting_doc"] += support
        stats["nonempty_support"] += body * support
        stats["first_open_support"] += body * support * (1 - prior)
    if expected:
        raise ValueError("Missing read")
    return stats


def exact_pair_p(u, v):
    return min(1.0, 2 * sum(comb(u + v, i) for i in range(min(u, v) + 1)) / 2 ** (u + v))


def read_evidence():
    with (HERE / "evidence.csv").open(encoding="utf-8", newline="") as inp:
        return list(csv.DictReader(inp))


def evidence_results(data, pairs, audit):
    """Check diagnostic labels against the paired IDs and the recorded decision point."""
    expected = {r["instance"]: int(r["num"]) for r in data if r["arm"] == "bm25"}
    base, policy, wins, losses, new_pages, new_support, missed = [], [], [], [], [], [], []
    for r in audit:
        num = int(r["num"])
        if expected.pop(r["instance"], None) != num:
            raise ValueError("Mismatched or duplicate evidence record")
        a, b = (pairs[num - 1][key] for key in ARMS)
        x, y = int(r["bm25_grounded_em"]), int(r["policy_grounded_em"])
        pages, support, missing = (int(r[k]) for k in ("base_new_docs", "base_new_support", "never_recovered"))
        if not (0 <= x <= a["em"] and 0 <= y <= b["em"] and 0 <= missing <= support <= pages):
            raise ValueError("Inconsistent evidence flags or search counts")
        if not b["change_at"] and (x != y or pages):
            raise ValueError("Unchanged path cannot diverge")
        for selected, dest in [(x, base), (y, policy), (x < y, wins), (x > y, losses),
                               (pages, new_pages), (support, new_support), (missing, missed)]:
            if selected:
                dest.append(num)
    if expected:
        raise ValueError("Missing evidence record")
    return {"bm25_grounded_em": len(base), "policy_grounded_em": len(policy),
            "grounded_win": sorted(wins), "grounded_loss": sorted(losses),
            "grounded_p": exact_pair_p(len(wins), len(losses)),
            "searches_with_new_docs": len(new_pages), "searches_with_new_support": len(new_support),
            "never_recovered_positions": sorted(missed)}


def summarize(data, sample, audit=None):
    pairs = validate(data, sample)
    changed = [p for p in pairs if p["bm25"]["change_at"]]
    diff = {key: [p["bm25"]["num"] for p in changed if p["policy"]["em"] - p["bm25"]["em"] == delta]
            for key, delta in (("win", 1), ("loss", -1), ("tie", 0))}
    u, v = len(diff["win"]), len(diff["loss"])
    exact = exact_pair_p(u, v)
    evidence = evidence_results(data, pairs, read_evidence()) if sample == "backtest100" else None
    arms = {arm: aggregate([p[arm] for p in pairs]) for arm in ARMS}
    return {"sample": sample, "arms": arms, "actual_net": sum(r["actual_net"] for r in arms.values()),
            "changed": {a: aggregate([p[a] for p in changed]) for a in ARMS} if changed else {},
            "by_hop": {a: {str(h): aggregate([p[a] for p in pairs if p[a]["hops"] == h])
                           for h in sorted({p[a]["hops"] for p in pairs})} for a in ARMS},
            "changed_by_outcome": diff, "exact_p": exact, "evidence": evidence,
            "reads": audit_reads(read_audit(sample) if audit is None else audit, changed)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=("dev6", "backtest100"), default="backtest100")
    args = parser.parse_args()
    print(json.dumps(summarize(read_metrics(args.sample), args.sample), indent=2))
