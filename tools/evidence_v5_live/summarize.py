"""Recompute the six independent V4/V5 pairs from counters only. No model access."""
from collections import Counter
from pathlib import Path
from statistics import mean, median
import csv
import json

FIELDS = ("calls", "prompt", "cached", "miss", "output", "raw", "net", "search", "actual",
          "returned", "empty", "syntax", "skipped", "fetch", "probe", "excerpt", "scanned",
          "exact", "soft", "rank", "reused", "reads", "tools", "focus", "long", "diagnostic",
          "repeat", "repairs", "directives", "visible", "visible_support", "changed", "v4_body",
          "v5_body", "alt_visible", "em")
ARMS = ("v4", "v5")


def records():
    path = Path(__file__).with_name("pairs.csv")
    with path.open(encoding="utf8") as f:
        return [{k: v if k == "arm" else float(v) if k in ("recall10", "f1") else int(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def aggregate(rows):
    result = {k: sum(r[k] for r in rows) for k in FIELDS}
    for key in ("em", "f1", "recall10"):
        result[key + "_pct"] = 100 * mean(r[key] for r in rows)
    result["n"] = len(rows)
    result["hit_pct"] = 100 * result["cached"] / result["prompt"]
    result["median_net"] = median(r["net"] for r in rows)
    result["mean_net"] = mean(r["net"] for r in rows)
    result["fixed_saved_pct"] = 100 * (1 - result["v5_body"] / result["v4_body"])
    return result


def paired(rows):
    base, trial = [aggregate([r for r in rows if r["arm"] == arm]) for arm in ARMS]
    return dict(v4=base, v5=trial,
                saved=base["net"] - trial["net"],
                saved_pct=100 * (1 - trial["net"] / base["net"]),
                search_delta=trial["actual"] - base["actual"],
                tool_delta=trial["tools"] - base["tools"])


def report():
    rows = records()
    ids = set(range(1, 7))
    assert len(rows) == 12
    by = {(r["arm"], r["pair"]): r for r in rows}
    assert set(by) == {(arm, i) for arm in ARMS for i in ids}
    for r in rows:
        assert 0 <= r["cached"] <= r["prompt"] and r["output"] > 0
        assert r["miss"] == r["prompt"] - r["cached"]
        assert r["raw"] == r["prompt"] + r["output"]
        assert r["net"] == r["miss"] + r["output"] == r["raw"] - r["cached"]
        assert r["search"] == r["actual"] + r["skipped"]
        assert r["search"] + r["fetch"] + 1 == r["calls"]
        assert r["reads"] == r["fetch"] + r["probe"]
        assert r["tools"] == r["actual"] + r["reads"]
        assert r["rank"] == r["exact"] + r["soft"]
        assert 0 <= r["visible_support"] <= r["visible"] <= 1
        assert 0 <= r["excerpt"] <= r["probe"] <= int(r["arm"] == "v5")
        assert r["em"] in (0, 1) and 0 <= r["f1"] <= 1 and 0 <= r["recall10"] <= 1
    assert Counter(by["v4", i]["hop"] for i in ids) == {2: 2, 3: 2, 4: 2}
    for i in ids:
        a, b = by["v4", i], by["v5", i]
        for k in ("hop", "first_input", "first_output_diff", "first_input_diff"):
            assert a[k] == b[k]
    full = paired(rows)
    full["net_total"] = full["v4"]["net"] + full["v5"]["net"]
    for k in ("net", "actual", "tools", "rank", "em"):
        delta = [by["v5", i][k] - by["v4", i][k] for i in sorted(ids)]
        full[k + "_delta_by_pair"] = delta
        full[k + "_lower_equal_higher"] = [sum(v < 0 for v in delta), delta.count(0),
                                           sum(v > 0 for v in delta)]
    full["leave_one_out_saved_pct"] = {
        str(i): paired([r for r in rows if r["pair"] != i])["saved_pct"] for i in sorted(ids)}
    return full


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
