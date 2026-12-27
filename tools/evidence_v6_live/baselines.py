"""Join the two SIEVE controls to the existing three arms. Standard library only."""
import csv
import json
from itertools import combinations
from pathlib import Path
from statistics import mean, median

from . import report as prior

NEW = ("stock", "fix")
ARMS = NEW + prior.ARMS
SOURCE = Path(__file__).with_name("controls.csv")
COLUMNS = (
    "arm num hop overlap complete em f1 recall10 calls prompt cached miss output net "
    "searches dispatched reads tools empty exact soft rank repairs eligible earliest "
    "no_action forced search_errors read_errors retries visible supported new_docs "
    "old_new_text same_text no_cards"
).split()


def load(path=SOURCE):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        if table.fieldnames != COLUMNS:
            raise ValueError("Unexpected control columns")
        return [{k: v if k == "arm" else float(v) if k in ("f1", "recall10") else int(v)
                 for k, v in row.items()} for row in table]


def join(controls, controllers):
    groups = prior.validate(controllers)
    # The original 90 transcripts contained no search_s response equal to "empty query".
    groups = {a: {i: dict(t, empty=0) for i, t in group.items()} for a, group in groups.items()}
    groups.update({a: {} for a in NEW})
    for r in controls:
        a, i = r["arm"], r["num"]
        if a not in NEW or i not in groups["v4"] or i in groups[a]:
            raise ValueError("Unexpected or duplicate control")
        ref = groups["v4"][i]
        if any(v < 0 for k, v in r.items() if k not in ("arm", "visible", "supported")):
            raise ValueError("Negative count")
        if not all((
            (ref["hop"], ref["overlap"]) == (r["hop"], r["overlap"]),
            r["complete"] in (0, 1), r["em"] in (0, 1), r["em"] <= r["complete"],
            0 <= r["f1"] <= r["complete"], 0 <= r["recall10"] <= 1,
            r["prompt"] == r["cached"] + r["miss"], r["net"] == r["miss"] + r["output"],
            r["searches"] == r["dispatched"], r["empty"] <= r["no_cards"],
            r["tools"] == r["dispatched"] + r["reads"],
            r["calls"] == r["tools"] + r["no_action"] + r["complete"],
            r["searches"] == r["new_docs"] + r["old_new_text"] + r["same_text"] + r["no_cards"],
            r["rank"] == r["exact"] + r["soft"], r["exact"] <= r["dispatched"] - r["empty"],
            r["repairs"] == (r["eligible"] if a == "fix" else 0),
            r["eligible"] <= r["searches"], bool(r["eligible"]) == bool(r["earliest"]),
            r["earliest"] <= r["calls"],
            (0 <= r["supported"] <= r["visible"] <= 1 if r["complete"]
             else r["supported"] == r["visible"] == -1)
        )):
            raise ValueError(f"Inconsistent control {a} / {i}")
        groups[a][i] = r
    if any(set(groups[a]) != set(groups["v4"]) for a in NEW):
        raise ValueError("Missing a planned slot")
    return {a: groups[a] for a in ARMS}


def summarize(rows):
    total = {k: sum(r[k] for r in rows) for k in (
        "complete em calls prompt cached miss output net searches dispatched reads tools empty "
        "exact soft rank repairs no_cards search_errors read_errors forced"
    ).split()}
    total.update(n=len(rows), accuracy=total["em"]/len(rows), f1=mean(t["f1"] for t in rows),
                 recall10=mean(t["recall10"] for t in rows), net_median=median(t["net"] for t in rows),
                 nonempty=total["dispatched"] - total["empty"], cache_rate=total["cached"]/total["prompt"],
                 visible=sum(t["visible"] for t in rows if t["complete"]),
                 supported=sum(t["supported"] for t in rows if t["complete"]),
                 correct_visible=sum(t["visible"]*t["em"] for t in rows if t["complete"]))
    return total


def report(controls, controllers):
    g = join(controls, controllers)
    planned = sorted(g["stock"])
    paired = [i for i in planned if all(g[a][i]["complete"] for a in ARMS)]
    subsets = {
        "planned": planned,
        "paired": paired,
        "no_overlap_paired": [i for i in paired if not g["stock"][i]["overlap"]],
        "paired_without_longest_fix": [i for i in paired if i != max(paired, key=lambda j: g["fix"][j]["net"])]
    }
    for h in (2, 3, 4):
        subsets[f"hop{h}"] = [i for i in planned if g["stock"][i]["hop"] == h]
    ret = {k: {a: summarize([g[a][i] for i in subset]) for a in ARMS} for k, subset in subsets.items()}
    ret["incomplete"] = {a: [i for i in planned if not g[a][i]["complete"]] for a in ARMS}
    matched = {a: {i: g[a][i] for i in paired} for a in ARMS}
    ret["changes"] = {f"{b}-{a}": prior.compare(matched[a], matched[b]) for a, b in combinations(ARMS, 2)}
    return ret


if __name__ == "__main__":
    print(json.dumps(report(load(), prior.load()), indent=2, sort_keys=True))
