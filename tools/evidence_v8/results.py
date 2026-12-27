"""Paired counts and actual incremental usage, standard library only."""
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
FIELDS = ("num hop shared search empty read exact soft repair steps "
          "add_search add_read add_exact add_soft "
          "b_changed c_changed b_seek b_proposed b_declared "
          "first_answer first_em first_agree first_gap first_fail second_call second_answer "
          "new_excerpt new_citation fresh_change "
          "hit_support new_support read_support target_visible compact_visible "
          "extra_visible added_target unseen_page unseen_read_support all_support after_support "
          "second_visible retained_extra").split() + [
              f"{a}_{k}" for a in ARMS for k in ("ok", "em", "f1", *COST)]


def validate(r):
    def require(condition):
        if not condition:
            raise ValueError(f"Invalid row {r['num']}")
    require(1 <= r["num"] <= 30 and r["hop"] in (2, 3, 4))
    require(0 <= r["shared"] <= r["hop"] and r["empty"] <= r["search"])
    require(r["search"]+r["read"] <= r["steps"])
    for k, v in r.items():
        require(v >= 0 and math.isfinite(v))
        if (k.endswith(("_ok", "_f1", "_em")) or k in FIELDS[FIELDS.index("add_search"):FIELDS.index("a_ok")]):
            require(v <= 1)
    for a in ARMS:
        require(r[a+"_cached"] <= r[a+"_input"])
        require(not r[a+"_em"] or r[a+"_f1"] == 1)
        if a == "a":
            require(r["a_ok"] <= r["a_calls"] <= 100)
            require(r["a_em"] <= r["a_ok"] and r["a_f1"] <= r["a_ok"])
        else:
            require(r[a+"_ok"] <= r["a_ok"])
            require(r[a+"_changed"] <= r[a+"_ok"])
            if not r[a+"_changed"]:
                require((r[a+"_em"], r[a+"_f1"]) == (r["a_em"], r["a_f1"]))
        if not r[a+"_calls"]:
            require(sum(r[a+"_"+k] for k in COST) == 0)
    require(r["b_ok"] == r["b_calls"])
    require(r["b_changed"] <= r["b_declared"] <= r["b_ok"])
    require(r["b_changed"] <= r["b_proposed"] <= r["b_ok"])
    require(r["b_declared"]+r["b_seek"] <= r["b_ok"])
    require(r["c_ok"] <= r["c_calls"] <= 2*r["a_ok"])
    require(r["first_answer"]+r["first_fail"]+r["first_gap"] == int(r["c_calls"] > 0))
    require(r["first_em"] <= r["first_answer"])
    require(r["first_agree"] <= r["first_answer"])
    require(r["c_calls"] == int(r["c_calls"] > 0) + r["second_call"])
    require(r["first_agree"]+r["first_fail"]+r["second_call"] <= 1)
    require(r["c_changed"] <= r["second_answer"] <= r["second_call"])
    require(r["add_read"] <= r["add_search"] <= r["first_gap"])
    require(r["add_soft"] <= r["add_exact"] <= r["add_search"])
    require(r["fresh_change"] <= r["new_citation"] <= r["new_excerpt"] <= r["add_search"])
    require(r["new_citation"] <= r["second_answer"] and r["fresh_change"] <= r["c_changed"])
    require(r["read_support"] <= r["add_read"] and r["read_support"] <= r["hit_support"])
    require(r["new_support"] <= r["hit_support"] <= r["add_search"])
    require(r["compact_visible"] <= r["target_visible"])
    require(r["added_target"] <= r["extra_visible"] <= r["add_search"])
    require(r["added_target"]+r["target_visible"] <= 1)
    require(r["new_support"] <= r["unseen_page"] <= r["add_search"])
    require(r["unseen_read_support"] <= min(r["new_support"], r["read_support"]))
    require(r["all_support"] <= r["after_support"] <= r["all_support"]+r["new_support"])
    require(r["second_visible"] <= r["second_call"])
    require(r["retained_extra"] <= min(r["second_visible"], r["added_target"]))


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
    counts["add_rank"] = counts["add_exact"] + counts["add_soft"]
    for k in ("search", "read", "rank"):
        counts["total_"+k] = counts[k]+counts["add_"+k]
    counts["support_wrong"] = sum(r["hit_support"]*(1-r["c_em"]) for r in rows)
    counts["gap_wrong"] = sum(r["first_gap"]*(1-r["a_em"]) for r in rows)
    counts["unseen_after_compression"] = sum(r["target_visible"]-r["compact_visible"] for r in rows)
    counts["visible_union"] = sum(max(r["compact_visible"], r["second_visible"]) for r in rows)
    counts["support_gains"] = counts["after_support"]-counts["all_support"]
    counts["v8_cheaper"] = sum(net(r, "c") < net(r, "b") for r in rows)
    counts["v8_more"] = sum(net(r, "c") > net(r, "b") for r in rows)
    for subset in ("add_search", "new_citation"):
        subset_rows = [r for r in rows if r[subset]]
        if subset_rows:
            pairs[subset] = contrast(subset_rows, "a", "c")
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


if __name__ == "__main__":
    print(json.dumps(panels(), indent=2, sort_keys=True, allow_nan=False))
