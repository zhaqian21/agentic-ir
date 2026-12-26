"""Recompute the paired MuSiQue comparison offline from per-episode metrics."""
from __future__ import annotations

import argparse
import csv
from itertools import combinations
import json
from math import comb
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
IDS = ROOT / "repro479/verify04/pilot-15.txt"
RESULTS = ROOT / "results/musique-longcat-comparison.csv"
FULL_IDS = ROOT / "repro479/verify04/pilot-100.txt"
ORIGINAL = ROOT / "results/musique-longcat-100.csv"
SUPPLEMENT = ROOT / "results/musique-longcat-supplement.csv"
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


def assemble(original, supplement, ids):
    """Keep every attempted case. Only replace entire triples at incomplete positions."""
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Original manifest must have distinct IDs")

    def unpack(rows):
        metrics, mapping, failures = [], {}, set()
        for raw in rows:
            if set(raw) != COLUMNS | {"num", "stopped"} or None in raw.values():
                raise ValueError("Unexpected trial columns")
            pos = int(raw["num"])
            qid = raw["instance"]
            if not 1 <= pos <= len(ids) or mapping.setdefault(pos, qid) != qid:
                raise ValueError("Inconsistent question position")
            if raw["stopped"] == "provider_rejected":
                if int(raw["em"]) or float(raw["f1"]):
                    raise ValueError("Rejected response cannot have a nonzero answer score")
                failures.add(pos)
            elif raw["stopped"] != "answer":
                raise ValueError("Unknown completion status")
            metrics.append({k: raw[k] for k in COLUMNS})
        if metrics:
            validate(metrics, list(mapping.values()))
        return metrics, mapping, failures

    base, positions, failed = unpack(original)
    extra, swaps, extra_failed = unpack(supplement)
    if positions != dict(enumerate(ids, 1)):
        raise ValueError("Original sample does not match its manifest")
    if set(swaps) != failed or extra_failed or set(swaps.values()) & set(ids):
        raise ValueError("Provide one complete, previously unused replacement per incomplete triple")
    for pos, qid in swaps.items():
        if qid.split("__")[1][0] != ids[pos - 1].split("__")[1][0]:
            raise ValueError("Replacement changes the hop stratum")
    common_ids = [qid for i, qid in enumerate(ids, 1) if i not in failed]
    common = [r for r in base if r["instance"] in common_ids]
    paired_ids = [swaps.get(i, qid) for i, qid in enumerate(ids, 1)]
    return {"original": (base, ids), "common": (common, common_ids),
            "paired": (common + extra, paired_ids)}


def load_sample(name):
    if name == "pilot":
        return read_metrics(), IDS.read_text(encoding="utf-8-sig").splitlines()
    ids = FULL_IDS.read_text(encoding="utf-8-sig").splitlines()
    return assemble(read_metrics(ORIGINAL), read_metrics(SUPPLEMENT), ids)[name]


def paired_pvalue(left, right):
    """Two-sided exact McNemar test conditional on the number of discordant pairs."""
    n = left + right
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(left, right) + 1)) / (2 ** n))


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
        counts["exact_p"] = paired_pvalue(len(counts[a]), len(counts[b]))
        pairs[f"{a}-{b}"] = counts
    return {"arms": totals, "by_hop": by_hop, "paired_correct": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include breakdowns by hops and question pairs")
    parser.add_argument("--sample", choices=("paired", "original", "common", "pilot"), default="paired",
                        help="100 complete pairs (default), original 100, 98 common cases, or first 15")
    args = parser.parse_args()
    rows, ids = load_sample(args.sample)
    report = summarize(rows, ids)
    report.update(sample=args.sample, ids=ids)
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
