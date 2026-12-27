"""Recompute the six real LongCat pairs using only the Python standard library."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

TABLE = Path(__file__).with_name("anonymous.csv")
ARMS = ("v3", "v4")
TOTALS = ("em", "grounded", "calls", "prompt", "cached", "uncached", "completion", "raw", "net",
          "search", "fetch", "empty", "syntax", "results", "rank", "cached_rank",
          "compacted", "cards", "full_body", "saved_body")


def paired(path=TABLE):
    pairs = {}
    with path.open(encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            arm = raw.pop("arm")
            r = {k: float(v) if k in ("f1", "recall10") else int(v) for k, v in raw.items()}
            pair = pairs.setdefault(r["pair"], {})
            if arm not in ARMS or arm in pair:
                raise ValueError("Invalid or repeated arm")
            pair[arm] = r
            if not (all(v >= 0 for v in r.values()) and r["em"] in (0, 1)
                    and r["grounded"] <= r["em"] <= r["f1"] <= 1 and r["recall10"] <= 1
                    and r["cached"] + r["uncached"] == r["prompt"]
                    and r["prompt"] + r["completion"] == r["raw"]
                    and r["net"] == r["raw"] - r["cached"] == r["uncached"] + r["completion"]
                    and r["calls"] == r["search"] + r["fetch"] + 1
                    and r["search"] == r["results"] + r["syntax"] + r["empty"]
                    and r["saved_body"] <= r["full_body"]
                    and 0 <= r["compacted"] <= r["calls"]
                    and bool(r["compacted"]) == bool(r["first_compact"]) == bool(r["saved_body"])
                    and (arm == "v4" or r["compacted"] == 0)):
                raise ValueError("Inconsistent accounting or action counts")
    if set(pairs) != set(range(1, 7)) or any(set(p) != set(ARMS) for p in pairs.values()):
        raise ValueError("Expected six complete pairs")
    for p in pairs.values():
        a, b = p["v3"], p["v4"]
        if not all(a[k] == b[k] for k in ("hops", "first_input", "first_output_diff", "first_input_diff")):
            raise ValueError("Different pair metadata")
    if Counter(p["v3"]["hops"] for p in pairs.values()) != {2: 2, 3: 2, 4: 2}:
        raise ValueError("Unbalanced sample")
    return pairs


def totals(pairs):
    out = {}
    for arm in ARMS:
        rows = [p[arm] for p in pairs.values()]
        d = {key: sum(r[key] for r in rows) for key in TOTALS}
        d.update(n=len(rows), accuracy=d["em"] / len(rows), f1=mean(r["f1"] for r in rows),
                 recall10=mean(r["recall10"] for r in rows), cache_rate=d["cached"] / d["prompt"],
                 tools=d["search"] + d["fetch"], packed_fraction=d["saved_body"] / d["full_body"])
        out[arm] = d
    a, b = out["v3"], out["v4"]
    out["net_delta"] = b["net"] - a["net"]
    out["net_reduction_percent"] = round(100 * (1 - b["net"] / a["net"]), 2)
    out["raw_change_percent"] = round(100 * (b["raw"] / a["raw"] - 1), 2)
    return out


def report():
    pairs = paired()
    primary = totals(pairs)
    valid = {i: p for i, p in pairs.items() if all(not r["empty"] for r in p.values())}
    sensitivity = [totals({j: p for j, p in pairs.items() if j != i})["net_reduction_percent"]
                   for i in pairs]
    total = sum(primary[a]["net"] for a in ARMS)
    if total != sum(r["uncached"] + r["completion"] for p in pairs.values() for r in p.values()):
        raise ValueError("Unexpected combined use")
    return dict(primary=primary, both_net=total, diagnostic_without_empty_pairs=totals(valid),
                leave_one_pair_out_range=[min(sensitivity), max(sensitivity)],
                lower_net=sum(p["v4"]["net"] < p["v3"]["net"] for p in pairs.values()),
                answers_improved=sum(p["v4"]["em"] > p["v3"]["em"] for p in pairs.values()),
                answers_lost=sum(p["v4"]["em"] < p["v3"]["em"] for p in pairs.values()),
                earlier_output_differences=sum(0 < p["v4"]["first_output_diff"] < p["v4"]["first_compact"]
                                               for p in pairs.values()))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
