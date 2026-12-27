"""Reconstruct the completed 100 from the unchanged offline table and the new suffixes."""
from __future__ import annotations

import json
from statistics import mean

from .summarize import HERE, load, unique, validate


def usage(calls, prompt, cached, output):
    if not (0 < calls <= 100 and 0 <= cached <= prompt and prompt > 0 and output >= 0):
        raise ValueError("Invalid usage")
    return dict(calls=calls, prompt=prompt, cached=cached, uncached=prompt - cached,
                output=output, raw=prompt + output, net=prompt - cached + output)


def segment(row, key):
    return usage(*(row[key + "_" + name] for name in ("calls", "prompt", "cached", "output")))


def add(rows):
    return {key: sum(item[key] for item in rows) for key in rows[0]}


def score(rows):
    return dict(n=len(rows), em=sum(r["em"] for r in rows), grounded_em=sum(r["grounded_em"] for r in rows),
                f1=mean(r["f1"] for r in rows), recall10=mean(r["recall10"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in ("calls", "net", "raw")})


def complete(records, checks, root=HERE):
    """Validate the actual fork of every new path before replacing historical tails."""
    paths, _, roles = validate(*(load(f, root) for f in
                                 ("candidates", "outcomes", "horizon", "coverage", "redirects")))
    expected = {(i,) for (i, v), row in roles.items() if v == "full" and not row["known"]}
    fresh, audit = unique(records, "num"), unique(checks, "num")
    if not expected or set(fresh) != expected or set(audit) != expected:
        raise ValueError("Missing redirect, duplicate, or extra continuation")
    original, full = [], []
    costs = {name: [] for name in ("prefix", "original_tail", "new", "original_first", "v3_first")}
    wins, losses = [], []
    for i in range(1, 101):
        b = paths[i, "original"]
        route = roles[i, "full"]
        if route["read"]:
            raise ValueError("This study continues redirects from the original branch only")
        original.append(b)
        if route["known"]:
            full.append(b)
            continue
        row, diag = fresh[i,], audit[i,]
        n = route["redirect"]
        if not (n == row["fork"] == row["prefix_calls"] and row["answered"] == 1
                and 0 <= row["grounded_em"] <= row["em"] <= 1
                and 0 <= row["f1"] <= 1 and 0 <= row["recall10"] <= 1
                and 0 <= row["errors"] <= row["search"] + row["fetch"] < row["steps"]
                and 0 <= diag["length_stops"] <= row["new_calls"]):
            raise ValueError("Invalid action or score")
        pre, old, new = (segment(row, key) for key in ("prefix", "original_tail", "new"))
        if any(pre[k] + old[k] != b[k] for k in ("raw", "net", "calls")):
            raise ValueError("Shared prefix and original suffix do not reconcile")
        joined = add([pre, new])
        if not joined["calls"] <= row["steps"] <= joined["calls"] + 1 or joined["calls"] > 100:
            raise ValueError("Invalid count of model calls or tool steps")
        for key, part in (("prefix", pre), ("original_tail", old), ("new", new)):
            costs[key].append(part)
        if diag["same_support_set"] not in (0, 1) or (
                diag["same_support_set"] and diag["original_supports"] != diag["v3_supports"]):
            raise ValueError("Invalid support set comparison")
        for key, tail, steps in (("original", old, b["steps"]), ("v3", new, row["steps"])):
            first = usage(1, *(diag[key + "_first_" + f] for f in ("prompt", "cached", "completion")))
            if any(first[k] > tail[k] or (tail["calls"] == 1 and first[k] != tail[k]) for k in first):
                raise ValueError("First request incompatible with suffix")
            costs[key + "_first"].append(first)
            start, size, net = (diag[key + "_cycle_" + k] for k in ("start", "length", "net"))
            if (not 0 <= diag[key + "_literal"] <= steps
                    or not 0 <= diag[key + "_late_support"] <= diag[key + "_supports"] <= diag[key + "_displayed"]
                    or ((start, size, net) != (0, 0, 0) and
                        not (n < start and size >= 4 and start + size <= steps and 0 <= net <= tail["net"]))):
                raise ValueError("Invalid diagnostic window")
        full.append({**row, **joined})
        if row["em"] > b["em"]:
            wins.append(i)
        if row["em"] < b["em"]:
            losses.append(i)
    result = {key: add(values) for key, values in costs.items()}
    a, b = score(original), score(full)
    delta = b["net"] - a["net"]
    if any(b[k] - a[k] != result["new"][k] - result["original_tail"][k] for k in ("net", "raw", "calls")):
        raise ValueError("Charged a prefix twice")
    return dict(original=a, full=b, wins=wins, losses=losses, ties=len(full) - len(wins) - len(losses),
                net_delta=delta, first_net_delta=result["v3_first"]["net"] - result["original_first"]["net"],
                same_support_sets=sum(d["same_support_set"] for d in checks), **result)


def summarize_completed(root=HERE):
    return complete(load("continuations", root), load("diagnostics", root), root)


if __name__ == "__main__":
    print(json.dumps(summarize_completed(), indent=2))
