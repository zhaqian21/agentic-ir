"""Paired counts and actual incremental usage, standard library only."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

TABLE = Path(__file__).with_name("results.csv")
EXTRA = TABLE.with_name("supplement.csv")
ARMS = ("a", "b", "c")
COST = ("calls", "input", "cached", "output")

COMMON = ("search empty read exact soft repair steps target_visible compact_visible a_all_support").split()
FLAGS = ("search read exact soft changed first_answer gap second_call second_answer "
         "hit_support new_support read_support new_page added_target second_visible "
         "lost_visible new_citation all_support").split()
DETAILS = ["start_cards", "kept_cards", "end_cards"]
GATE = ("c_open c_invalid c_blocked c_anchored c_skip c_restored c_no_gain c_closed c_check_failed").split()
FIELDS = (["num", "hop", "shared"] + COMMON +
          [a+"_"+k for a in ("b", "c") for k in FLAGS+DETAILS] + GATE +
          [a+"_"+k for a in ARMS for k in ("ok", "em", "f1", *COST)])


def validate(r, *, max_num=30):
    def require(condition):
        if not condition:
            raise ValueError(f"Invalid row {r['num']}")
    require(set(r) == set(FIELDS))
    require(1 <= r["num"] <= max_num and r["hop"] in (2, 3, 4))
    require(0 <= r["shared"] <= r["hop"] and r["empty"] <= r["search"])
    require(r["search"]+r["read"] <= r["steps"])
    require(r["compact_visible"] <= r["target_visible"] <= 1)
    require(r["a_all_support"] <= 1)
    for k, v in r.items():
        require(v >= 0 and math.isfinite(v))
        if k.endswith(("_ok", "_f1", "_em")) or k in GATE:
            require(v <= 1)
    for a in ARMS:
        require(r[a+"_cached"] <= r[a+"_input"])
        require(not r[a+"_em"] or r[a+"_f1"] == 1)
        if not r[a+"_calls"]:
            require(sum(r[a+"_"+k] for k in COST) == 0)
        if a == "a":
            require(r["a_ok"] <= r["a_calls"] <= 100)
            require(r["a_em"] <= r["a_ok"] and r["a_f1"] <= r["a_ok"])
            continue
        def get(k):
            return r[a+"_"+k]
        require(all(get(k) <= 1 for k in FLAGS))
        require(get("ok") <= get("calls") <= 2*r["a_ok"])
        require(get("changed") <= get("ok"))
        if not get("changed"):
            require((get("em"), get("f1")) == (r["a_em"], r["a_f1"]))
        require(get("first_answer")+get("gap") <= int(get("calls") > 0))
        require(get("calls") == int(get("calls") > 0) + get("second_call"))
        require(get("changed") <= get("second_answer") <= get("second_call"))
        require(get("read") <= get("search") <= get("gap"))
        require(get("soft") <= get("exact") <= get("search"))
        require(get("new_support") <= get("hit_support") <= get("search"))
        require(get("new_support") <= get("new_page") <= get("search"))
        require(r["a_all_support"] <= get("all_support") <= r["a_all_support"] + get("new_support"))
        require(get("read_support") <= min(get("read"), get("hit_support")))
        require(get("new_citation") <= min(get("search"), get("second_answer")))
        require(get("added_target") <= get("search"))
        require(get("added_target")+r["target_visible"] <= 1)
        require(get("second_visible") <= get("second_call"))
        require(get("lost_visible") == int(get("second_call") and r["compact_visible"] and not get("second_visible")))
        require(get("kept_cards") <= min(get("start_cards"), get("end_cards")))
        if not get("second_call"):
            require(get("start_cards") == get("end_cards") == 0)
    require(r["c_start_cards"] == r["c_kept_cards"] and r["c_lost_visible"] == 0)
    require(r["c_search"] + r["c_skip"] + r["c_restored"] == r["c_gap"])
    require(r["c_search"] <= r["c_anchored"] <= r["c_gap"])
    require(r["c_no_gain"] <= r["c_search"])


def load(path=TABLE, supplemental=False):
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected schema")
        data = [{k: float(v) if k.endswith("_f1") else int(v) for k, v in row.items()}
                for row in reader]
    if supplemental:
        if len({r["num"] for r in data}) != len(data) or not all(r["a_ok"] for r in data):
            raise ValueError("Invalid supplemental rows")
    elif (sorted(r["num"] for r in data) != list(range(1, 31)) or
            Counter(r["hop"] for r in data) != {2: 10, 3: 10, 4: 10}):
        raise ValueError("Unpaired panel")
    for row in data:
        validate(row)
    return data


def combine(primary, supplemental):
    """Supplement only a missing draft. Never replace a valid answer, including a wrong one."""
    index = {r["num"]: r for r in supplemental}
    missing = {r["num"] for r in primary if not r["a_ok"]}
    if len(supplemental) != len(index) or not set(index) <= missing:
        raise ValueError("Can only substitute one row per missing draft")
    for old in primary:
        if old["num"] in index:
            new = index[old["num"]]
            if (old["hop"], old["shared"]) != (new["hop"], new["shared"]):
                raise ValueError("Supplement stratum mismatch")
            if not new["a_ok"]:
                raise ValueError("Incomplete replacement")
    return [index.get(r["num"], r) for r in primary]


def exact_p(wins, losses):
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)


def net(row, arm):
    return row[arm+"_input"] - row[arm+"_cached"] + row[arm+"_output"]


def usage(rows, arms):
    sums = {k: sum(r[a+"_"+k] for a in arms for r in rows) for k in COST}
    values = sorted(sum(net(r, a) for a in arms) for r in rows)
    sums.update(miss=sums["input"] - sums["cached"], net=sum(values), mean=mean(values),
                median=median(values), p95=values[math.ceil(.95 * len(rows))-1], max=max(values))
    return sums


def contrast(rows, base, treatment):
    diffs = [r[treatment+"_em"] - r[base+"_em"] for r in rows]
    wins, losses = diffs.count(1), diffs.count(-1)
    return dict(wins=wins, losses=losses, tied=len(diffs)-wins-losses, delta=mean(diffs),
                p=exact_p(wins, losses))


def summary(rows):
    if not rows:
        return {"n": 0}
    results = {}
    for a in ARMS:
        results[a] = dict(correct=sum(r[a+"_em"] for r in rows), em=mean(r[a+"_em"] for r in rows),
                          f1=mean(r[a+"_f1"] for r in rows), ok=sum(r[a+"_ok"] for r in rows),
                          path=usage(rows, ["a"] if a == "a" else ["a", a]),
                          increment=usage(rows, [a]))
    pairs = {b+"-"+a: contrast(rows, a, b)
             for a, b in (("a", "b"), ("a", "c"), ("b", "c"))}
    counts = {k: sum(r[k] for r in rows) for k in FIELDS[3:FIELDS.index("a_ok")]}
    counts["rank"] = counts["exact"] + counts["soft"]
    for a in ("b", "c"):
        counts[a+"_rank"] = counts[a+"_exact"] + counts[a+"_soft"]
        for k in ("search", "read", "rank"):
            results[a][k] = counts[k]+counts[a+"_"+k]
        counts[a+"_search_on_wrong"] = sum(r[a+"_search"]*(1-r["a_em"]) for r in rows)
    for k in ("search", "read", "rank"):
        results["a"][k] = counts[k]
        counts["physical_"+k] = counts[k]+counts["b_"+k]+counts["c_"+k]
    counts["v9_cheaper"] = sum(net(r, "c") < net(r, "b") for r in rows)
    counts["v9_more"] = sum(net(r, "c") > net(r, "b") for r in rows)
    counts["both_searched"] = sum(r["b_search"]*r["c_search"] for r in rows)
    return dict(n=len(rows), arms=results, pairs=pairs, counts=counts, physical=usage(rows, ARMS))


def analyze(rows):
    return dict(planned=summary(rows),
                complete=summary([r for r in rows if all(r[a+"_ok"] for a in ARMS)]),
                no_overlap=summary([r for r in rows if not r["shared"]]),
                hops={str(h): summary([r for r in rows if r["hop"] == h]) for h in (2, 3, 4)})


def panels():
    primary, extra = load(), load(EXTRA, True) if EXTRA.exists() else []
    paired = combine(primary, extra)
    return {"primary": analyze(primary), "supplemental": summary(extra), "paired": analyze(paired),
            "physical_all": usage(primary+extra, ARMS)}


def breakdown(rows):
    """Diagnostic partitions, computed after scoring. No row is dropped from the totals."""
    def subset(items):
        return dict(n=len(items),
                    v8_minus_v9_net=sum(net(r, "b")-net(r, "c") for r in items),
                    correct={a: sum(r[a+"_em"] for r in items) for a in ARMS},
                    **{a+"_"+k: sum(r[a+"_"+k] for r in items)
                       for a in ("b", "c")
                       for k in ("search", "new_support", "changed", "start_cards", "kept_cards")})

    categories = {}
    for r in rows:
        if not r["a_ok"]:
            label = "missing"
        elif r["c_invalid"]:
            label = "invalid"
        elif r["c_open"]:
            label = "open"
        elif r["c_skip"]:
            label = "skipped_gap"
        elif r["c_search"]:
            label = "searched"
        else:
            label = "other"
        categories.setdefault(label, []).append(r)
    common = [r for r in rows if r["b_second_call"] and r["c_second_call"]]
    return dict(by_first_decision={k: subset(v) for k, v in sorted(categories.items())},
                both_second=subset(common), all_rows=subset(rows))


def diagnostics():
    primary, extra = load(), load(EXTRA, True) if EXTRA.exists() else []
    physical = summary(primary+extra)["counts"]
    return dict(primary=breakdown(primary), sensitivity=breakdown(combine(primary, extra)),
                actual_tools={k: physical["physical_"+k] for k in ("search", "read", "rank")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", action="store_true", help="Explain the paired cost difference")
    output = diagnostics() if parser.parse_args().diagnostics else panels()
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
