"""Recompute paired MuSiQue pilot results offline from numeric episode metrics."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
IDS = ROOT / "repro479/verify04/pilot-15.txt"
RESULTS = ROOT / "results/musique-longcat-comparison.csv"
ARMS = ("bm25", "bge", "fused")
COUNTS = ("calls", "prompt", "cached", "output", "search", "fetch", "empty", "tool_errors")
RATES = ("f1", "recall10")
COLUMNS = {"instance", "arm", "hops", "em", *RATES, *COUNTS}


def read_metrics(path=RESULTS):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(rows, ids):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty or duplicate question IDs in manifest")
    grouped = {arm: {} for arm in ARMS}
    for row in rows:
        if set(row) != COLUMNS or any(value is None for value in row.values()):
            raise ValueError("Unexpected episode columns")
        qid, arm = row["instance"], row["arm"]
        if arm not in grouped or qid not in ids or qid in grouped[arm]:
            raise ValueError(f"Unknown or repeated episode: {arm} {qid}")
        r = {k: int(row[k]) for k in (*COUNTS, "em", "hops")}
        r.update({k: float(row[k]) for k in RATES})
        if not qid.startswith(f"musique_structured__{r['hops']}hop"):
            raise ValueError(f"Hop count mismatch: {qid}")
        if r["em"] not in (0, 1) or any(not 0 <= r[k] <= 1 for k in RATES):
            raise ValueError(f"Invalid score: {qid}")
        if any(r[k] < 0 for k in COUNTS) or r["cached"] > r["prompt"]:
            raise ValueError(f"Invalid token or call count: {qid}")
        if not 1 <= r["calls"] <= 100 or r["empty"] > r["search"]:
            raise ValueError(f"Invalid episode length or empty search count: {qid}")
        r["uncached"] = r["prompt"] - r["cached"]
        r["net"] = r["uncached"] + r["output"]
        r["raw"] = r["prompt"] + r["output"]
        grouped[arm][qid] = r
    if any(set(group) != set(ids) for group in grouped.values()):
        raise ValueError("Missing episodes for one or more arms")
    return grouped


def aggregate(records):
    n = len(records)
    correct = sum(r["em"] for r in records)
    sums = {k: sum(r[k] for r in records) for k in (*COUNTS, "uncached", "raw", "net")}
    return {
        "n": n, "correct": correct, "em": correct / n,
        **{k: statistics.mean(r[k] for r in records) for k in RATES},
        **sums, "mean_net": sums["net"] / n,
        "median_net": statistics.median(r["net"] for r in records),
    }


def summarize(rows, ids):
    arms = validate(rows, ids)
    totals, by_hop, pairs = {}, {}, {}
    for arm, data in arms.items():
        records = [data[q] for q in ids]
        totals[arm] = aggregate(records)
        by_hop[arm] = {
            str(h): aggregate([r for r in records if r["hops"] == h])
            for h in sorted({r["hops"] for r in records})
        }
    for a, b in combinations(ARMS, 2):
        counts = {"both": [], "neither": [], a: [], b: []}
        for i, q in enumerate(ids, 1):
            x, y = arms[a][q]["em"], arms[b][q]["em"]
            key = ("both" if x else "neither") if x == y else (a if x else b)
            counts[key].append(i)
        pairs[f"{a}-{b}"] = counts
    return {"arms": totals, "by_hop": by_hop, "paired_correct": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include breakdowns by hops and question pairs")
    args = parser.parse_args()
    report = summarize(read_metrics(), IDS.read_text(encoding="utf-8-sig").splitlines())
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    print("| 排序 | 答对 | EM | F1 | 召回率@10 | 模型调用 | 未命中输入 | 输出 | 净 token |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in report["arms"].items():
        label = {"bm25": "BM25", "bge": "BGE-Base", "fused": "BM25 + BGE-Base"}[name]
        print(f"| {label} | {m['correct']}/{m['n']} | {m['em']:.1%} | {m['f1']:.1%} | "
              f"{m['recall10']:.1%} | {m['calls']:,} | {m['uncached']:,} | "
              f"{m['output']:,} | {m['net']:,} |")


if __name__ == "__main__":
    main()
