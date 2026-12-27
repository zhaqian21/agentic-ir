"""Reconcile structure checks, first changed steps and independent API accounting."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent


def table(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return [{k: v if k in ("group", "arm") else float(v) if k in ("f1", "recall10")
                 else int(v) if v else None for k, v in r.items()}
                for r in csv.DictReader(f)]


def sum_fields(data, *names):
    return {k: sum(r[k] for r in data) for k in names}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def report():
    main, transfer = table("calls.csv"), table("transfer.csv")
    forks, trials = table("branches.csv"), table("online.csv")
    require(len(main) == len(transfer) == 3, "Missing cohorts")
    for r in main + transfer:
        require(r["empty"] == r["repaired_empty"] + r["unresolved_empty"], "Unclassified empty")
        require(0 <= r["empty"] <= r["searches"] <= r["turns"], "Bad search count")
    for r in main:
        require(r["same_episodes"] + r["changed_episodes"] == r["episodes"], "Incomplete replay")
        require(r["changed_episodes"] == r["affected"] == sum(
            f["group"] == r["group"] for f in forks), "Missing branch")
    require(len(forks) == len(trials) == 3, "Missing continuations")
    for i, (f, t) in enumerate(zip(forks, trials), 1):
        require(i == t["episode"] and f["first"] == 1, "Branch index")
        require(t["old_empty"] == f["old_empty"] and t["old_net"] == f["old_net"]
                and f["old_net_after_first"] + t["shared_net"] == t["old_net"], "Prefix accounting")
        require(t["primary_answered"] + t["blocked"] + t["budget_stop"] == 1, "Completion status")
        require(t["extra_answered"] <= t["budget_stop"], "Unrequested supplement")
        for mode in ("primary", "extra"):
            value = t[mode + "_correct"]
            present = t[mode + "_answered"]
            require((present == 0 and value is None) or (present == 1 and value in (0, 1)),
                    "Unobserved answers must remain unscored")
        require(t["search"] == t["results"] + t["empty"] + t["syntax"], "Retrieval accounting")
        require(t["search"] + t["fetch"] + t["primary_answered"] == t["new_calls"] + 1,
                "Each path reused one initial call")
        for prefix, net in (("new_", "new_net"), ("extra_", "supplement")):
            prompt, cached, output = (t[prefix + k] for k in ("prompt", "cached", "output"))
            require(0 <= cached <= prompt and output >= 0 and prompt - cached + output == t[net],
                    "Unreconciled API counters")

    offline = sum_fields(main, "episodes", "turns", "searches", "empty", "repaired_empty",
                         "unresolved_empty", "other_changes", "same_episodes", "same_calls",
                         "same_decisions", "changed_episodes")
    live = sum_fields(trials, "old_empty", "new_calls", "search", "fetch", "results", "empty", "syntax",
                      "primary_answered", "blocked", "budget_stop", "extra_answered", "shared_net",
                      "new_net", "supplement")
    live["reported_net"] = live["new_net"] + live["supplement"]
    live["reported_calls"] = live["new_calls"] + live["extra_answered"]
    for mode in ("primary", "extra"):
        live[mode + "_correct"] = sum(t[mode + "_correct"] for t in trials if t[mode + "_answered"])
    comparison = table("dev6.csv")
    require([r["arm"] for r in comparison] == ["v3", "v4", "v4_fixed"], "Missing dev arms")
    for r in comparison:
        require(r["n"] == 6 and r["tools"] == r["search"] + r["fetch"]
                and r["calls"] == r["tools"] + r["n"]
                and r["net"] == r["prompt"] - r["cached"] + r["output"], "Invalid dev summary")
    base, original, fixed = comparison
    branch = trials[2]
    require(forks[2]["group"] == "dev_v4" and branch["primary_answered"] == 1,
            "Need a normal answer to replace that recorded path")
    require(fixed["net"] == original["net"] - branch["old_net"]
            + branch["shared_net"] + branch["new_net"], "Changed path accounting")
    dev = dict(rows=comparison, net_reduction_vs_v3=round(100 * (1 - fixed["net"] / base["net"]), 2),
               search_reduction_vs_v3=round(100 * (1 - fixed["search"] / base["search"]), 2))
    return dict(offline=offline, transfer=transfer, live=live, diagnostic_dev6=dev)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
