"""Verify numerical exports and summarize branch support, costs and one-tool evidence."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent / "numbers"
ARMS = ("bm25", "bge", "fused")
GATES = ("original", "v1", "v2", "v3")
MODES = ("read", "full", "redirect")
TEXT = {"arm", "read_reason", "reason", "cause", "version", "variant"}
REAL = {"f1", "recall10", "read_score", "search_score"}


def load(name, root=HERE):
    with (root / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return [{k: (s if k in TEXT else float(s) if k in REAL else int(s)) for k, s in row.items()}
                for row in csv.DictReader(f)]


def unique(rows, *fields):
    result = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        if key in result or not 1 <= row["num"] <= 100:
            raise ValueError("Duplicate record or invalid position")
        result[key] = row
    return result


def validate(candidates, outcomes, windows, policies, pivots):
    unique(candidates, "num", "arm", "call")
    first = [r for r in candidates if r["first"]]
    unique(first, "num", "arm")
    if len(candidates) != 973 or Counter(r["arm"] for r in first) != dict(bm25=47, bge=50, fused=46):
        raise ValueError("Incomplete candidate data")
    for r in candidates:
        if not (r["arm"] in ARMS and 1 < r["call"] < 100 and 0 <= r["first"] <= 1
                and r["first"] == int(r["v2"] != -1) and -1 <= r["v2"] <= 1
                and r["v3"] == int(r["reason"] == "missing-field")
                and 0 <= r["read_score"] <= 1 and 0 <= r["search_score"] <= 1
                and (not r["v3"] or r["read_score"] > r["search_score"])
                and 0 <= r["read_clue"] <= r["useful_read"] <= r["nonempty"] <= 1
                and 0 <= r["search_clue"] <= r["useful_search"] <= 1
                and 0 <= r["new_support"] <= r["useful_search"]
                and 0 <= r["read_known"] <= 1 and 0 <= r["search_known"] <= 1):
            raise ValueError("Invalid candidate or evidence")
    decisions = {r["num"]: r for r in first if r["arm"] == "bm25"}
    cohort = set(range(1, 101))
    paths = unique(outcomes, "num", "arm")
    if set(paths) != ({(n, "original") for n in cohort} | {(n, "read") for n in decisions}):
        raise ValueError("Missing or extra historical path")
    for (q, arm), p in paths.items():
        if not (p["call"] == (decisions[q]["call"] if q in decisions else 0)
                and p["call"] < p["calls"] <= 100 and p["calls"] <= p["steps"] <= p["calls"] + 1 and 0 < p["net"] <= p["raw"]
                and 0 <= p["grounded_em"] <= p["em"] <= 1 and 0 <= p["f1"] <= 1
                and 0 <= p["recall10"] <= 1):
            raise ValueError("Invalid historical outcome")
    if set(unique(windows, "num")) != {(n,) for n in decisions}:
        raise ValueError("Missing or extra window")
    for r in windows:
        if not all(1 <= r[a+"_steps"] <= 3 and min(r[a+"_docs"], r[a+"_clues"]) >= 0
                   for a in ("original", "read")):
            raise ValueError("Invalid observation window")
    roles = unique(policies, "num", "variant")
    if set(roles) != {(n, v) for n in cohort for v in MODES}:
        raise ValueError("Missing or extra policy")
    required = set()
    for (q, v), p in roles.items():
        selected = p["read"]
        if selected not in (0, 1) or (selected and (v == "redirect" or q not in decisions)):
            raise ValueError("Impossible read")
        chosen = paths[q, "read" if selected else "original"]
        if v == "read" and (selected != decisions.get(q, {}).get("v3", 0) or p["redirect"]):
            raise ValueError("Unmatched gate")
        if p["known"] == 1:
            if p["redirect"] or p["verified_steps"] != chosen["steps"]:
                raise ValueError("No verified continuation")
        elif (p["known"] != 0 or p["redirect"] != p["verified_steps"] + 1
              or not 1 < p["redirect"] < chosen["calls"]
              or (selected and p["redirect"] <= chosen["call"])):
            raise ValueError("Invalid missing branch")
        else:
            required.add((q, v, p["redirect"]))
    unique(pivots, "version", "num", "call")
    for version in ("initial", "fixed"):
        matches = {(r["num"], v, r["call"]) for r in pivots if r["version"] == version
                   for v in ("full", "redirect") if r[v]}
        if required != matches:
            raise ValueError("Unobserved branch coverage does not match redirects")
    for r in pivots:
        if r["version"] not in ("initial", "fixed") or r["cause"] not in ("identical", "stalled"):
            raise ValueError("Unknown profile or trigger")
        for a in ("baseline", "changed"):
            if not (0 <= r[a+"_new_support"] <= r[a+"_new_docs"] <= r[a+"_documents"]
                    and 0 <= r[a+"_clue"] <= 1 and 0 <= r[a+"_known"] <= 1
                    and r[a+"_useful"] == int(bool(r[a+"_new_support"] or r[a+"_clue"]))):
                raise ValueError("Bad retrieval result")
    return paths, decisions, roles


def use(row, gate):
    return {"v1": True, "original": False, "v2": bool(row["v2"]), "v3": bool(row["v3"])}[gate]


def outcomes_for(paths, routes):
    """A missing answer is neither scored zero nor borrowed from the original trajectory."""
    paired = [(paths[i, a], paths[i, "original"]) for i, a in routes.items() if a is not None]
    missing = [i for i, a in routes.items() if a is None]
    correct = sum(x["em"] for x, _ in paired)
    baseline = sum(y["em"] for _, y in paired)
    summary = dict(covered=len(paired), missing=missing, known_correct=correct,
                   baseline_on_known=baseline, possible_correct=[correct, correct + len(missing)],
                   wins=sum(x["em"] > y["em"] for x, y in paired),
                   losses=sum(x["em"] < y["em"] for x, y in paired))
    if not missing:
        summary.update({k: sum(x[k] for x, _ in paired) for k in ("grounded_em", "net", "raw", "calls")})
        summary.update({k: mean(x[k] for x, _ in paired) for k in ("f1", "recall10")})
    return summary


def immediate(rows, gate):
    read = [r for r in rows if use(r, gate)]
    search = [r for r in rows if not use(r, gate)]
    score = (sum(r["useful_read"] + r["read_clue"] for r in read)
             + sum(r["useful_search"] + r["search_clue"] for r in search)) / 2
    return dict(n=len(rows), reads=len(read), empty=sum(1 - r["nonempty"] for r in read),
                novel_support_text=sum(r["useful_read"] for r in read),
                retained=sum(r["new_support"] for r in search),
                read_clues=sum(r["read_clue"] for r in read),
                search_clues=sum(r["search_clue"] for r in search), value=score)


def direction(rows, gate):
    changes = [r["useful_read"] + r["read_clue"] - r["useful_search"] - r["search_clue"]
               for r in rows]
    better = sum(x > 0 for x in changes)
    worse = sum(x < 0 for x in changes)
    chosen = [use(r, gate) for r in rows]
    return dict(advantage=better, harm=worse, equal=len(rows) - better - worse,
                taken_better=sum(c and x > 0 for c, x in zip(chosen, changes)),
                taken_worse=sum(c and x < 0 for c, x in zip(chosen, changes)))


def windows_for(windows, decisions, gate):
    def pair(r):
        name = "read" if use(decisions[r["num"]], gate) else "original"
        return r[name+"_docs"], r[name+"_clues"]

    differences = [sum(pair(r)) - r["original_docs"] - r["original_clues"] for r in windows]
    return dict(docs=sum(pair(r)[0] for r in windows), clues=sum(pair(r)[1] for r in windows),
                wins=sum(n > 0 for n in differences), losses=sum(n < 0 for n in differences),
                ties=differences.count(0))


def pivot_scores(rows):
    out = dict(n=len(rows), triggers=dict(Counter(t["cause"] for t in rows)))
    for side in ("baseline", "changed"):
        out[side] = {k: sum(r[side+"_"+k] for r in rows)
                     for k in ("new_docs", "new_support", "clue", "useful", "known")}
        out[side]["no_new_docs"] = sum(not r[side+"_new_docs"] for r in rows)
    out["lost_useful"] = sum(r["baseline_useful"] > r["changed_useful"] for r in rows)
    out["gained_useful"] = sum(r["baseline_useful"] < r["changed_useful"] for r in rows)
    return out


def summarize(root=HERE):
    candidates, raw, windows, policies, pivots = (load(f, root) for f in
                                                  ("candidates", "outcomes", "horizon", "coverage", "redirects"))
    paths, decisions, roles = validate(candidates, raw, windows, policies, pivots)
    summary = {"answers": {}, "single_step": {}, "three_tools": {}, "redirects": {}}
    for gate in GATES:
        routes = {i: "read" if i in decisions and use(decisions[i], gate) else "original"
                  for i in range(1, 101)}
        key = "read" if gate == "v3" else gate
        summary["answers"][key] = outcomes_for(paths, routes)
        summary["three_tools"][key] = windows_for(windows, decisions, gate)
    for mode in ("full", "redirect"):
        routes = {i: (("read" if v["read"] else "original") if v["known"] else None)
                  for (i, name), v in roles.items() if name == mode}
        summary["answers"][mode] = outcomes_for(paths, routes)
    for arm in ARMS:
        subset = [r for r in candidates if r["first"] and r["arm"] == arm]
        known = [r for r in subset if r["read_known"] and r["search_known"]]
        summary["single_step"][arm] = {
            "read_reasons": dict(Counter(r["read_reason"] for r in subset)),
            "all": {g: dict(**immediate(subset, g), **direction(subset, g)) for g in GATES},
            "aligned": {g: dict(**immediate(known, g), **direction(known, g)) for g in GATES},
        }
    for version in ("initial", "fixed"):
        summary["redirects"][version] = pivot_scores([r for r in pivots if r["version"] == version and r["full"]])
    summary["diagnostic"] = dict(n=len(candidates), positive=sum(r["read_score"] > 0 for r in candidates),
                                 reads=sum(r["v3"] for r in candidates),
                                 first=sum(r["first"] for r in candidates))
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
