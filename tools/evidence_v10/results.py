"""Recompute paired outcomes, historical costs and intervention bounds from numeric exports."""
from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
import json
import math
import statistics


HERE = Path(__file__).resolve().parent
POLICIES = ("main", "quarter", "three_quarters", "no_plateau", "no_repetition",
            "no_pressure", "no_spending")
STOPS = ("none", "repeated_field", "pressure", "spending", "plateau")
STATES = ("absent", "open", "invalid", "partial", "gap", "answer")
NAMES = dict(a="draft", b="v8", c="v9", d="v10_fixed", shadow="no_direct")
COSTS = ("input", "cached", "output", "calls", "search", "read", "rank")
BASE_COLS = ("num supplement hop overlap complete exact_hits soft_hits visible old_invalid old_citation "
             "old_bare direct no_evidence ticket_input state quote_failed quote_recovered quote_connected "
             "expanded located proposal proposal_same proposal_correct recovered_before_search veto_repeated")
COMMON = "em f1 calls input cached output search read rank new_support all_support changed"
EXTRA = "hit_support read_support pending added"
PATH_COLS = "num supplement policy trigger calls net search read rank hits pending encoded visible".split()


def read(path, columns):
    result = []
    with path.open(encoding="utf8", newline="") as f:
        rows = csv.DictReader(f)
        if sorted(columns) != sorted(rows.fieldnames or []):
            raise ValueError("Unexpected table schema")
        for row in rows:
            values = {k: (float(v) if k.endswith("_f1") else int(v)) for k, v in row.items()}
            if not all(math.isfinite(v) and v >= 0 for v in values.values()):
                raise ValueError("Invalid numeric record")
            result.append(values)
    return result


def net(r, arm):
    return r[arm+"_input"] - r[arm+"_cached"] + r[arm+"_output"]


def check_row(r):
    for flag in ("overlap complete supplement visible old_invalid old_citation old_bare direct "
                 "no_evidence quote_failed quote_recovered quote_connected expanded located proposal "
                 "proposal_same proposal_correct recovered_before_search veto_repeated").split():
        if r[flag] not in (0, 1):
            raise ValueError("Invalid binary indicator")
    for arm in NAMES:
        for flag in ("em", "changed", "new_support", "all_support"):
            if r[arm+"_"+flag] not in (0, 1):
                raise ValueError("Invalid arm indicator")
        if not 0 <= r[arm+"_em"] <= r[arm+"_f1"] <= 1 or r[arm+"_cached"] > r[arm+"_input"]:
            raise ValueError("Bad score or receipt")
        if not r[arm+"_changed"] and any(r[arm+"_"+k] != r["a_"+k] for k in ("em", "f1")):
            raise ValueError("Score changed without an answer change")
        if not r[arm+"_calls"] and net(r, arm) != 0:
            raise ValueError("Unattributed token cost")
    if r["a_changed"] or r["a_new_support"] or r["exact_hits"] + r["soft_hits"] > r["a_rank"]:
        raise ValueError("Invalid draft")
    if r["d_calls"] + r["direct"] + r["no_evidence"] != r["complete"]:
        raise ValueError("Missing or duplicate first review")
    if not 0 <= r["state"] < len(STATES) or bool(r["state"]) != bool(r["complete"]):
        raise ValueError("Inconsistent first diagnostic")
    if not (r["old_bare"] <= r["old_citation"] <= r["old_invalid"] <= r["complete"]):
        raise ValueError("Inconsistent rejection counts")
    if (r["quote_recovered"] != r["old_citation"] * (1-r["quote_failed"])
            or r["quote_connected"] != r["old_citation"] * int(r["state"] in (4, 5))):
        raise ValueError("Inconsistent citation diagnostic")
    for arm in ("d", "shadow"):
        if not 0 <= r[arm+"_read"] <= r[arm+"_search"] <= r[arm+"_calls"] <= r["complete"]:
            raise ValueError("Extra lookup outside review budget")
        if r[arm+"_changed"] + r[arm+"_pending"] > r[arm+"_calls"]:
            raise ValueError("Replacement conflicts with unresolved request")
    if bool(r["ticket_input"]) != bool(r["d_pending"]):
        raise ValueError("Unexpected follow-up")
    if not r["direct"] and any(r["d_"+k] != r["shadow_"+k] for k in (COMMON+" "+EXTRA).split()):
        raise ValueError("Ablation changed the wrong record")


def check_path(r, p):
    if p["trigger"] >= len(STOPS) or p["policy"] >= len(POLICIES) or p["visible"] > p["pending"]:
        raise ValueError("Unknown stream mode")
    if p["pending"] not in (0, 1) or bool(p["encoded"]) != bool(p["pending"]):
        raise ValueError("Missing new input")
    if (not 0 < p["calls"] <= r["a_calls"] or p["net"] > net(r, "a")
            or p["read"] > r["a_read"] or p["search"] > r["a_search"]):
        raise ValueError("Prefix exceeds stored draft")
    hits = r["exact_hits"]+r["soft_hits"]
    if p["hits"] > hits or p["rank"] > r["a_rank"]-hits:
        raise ValueError("Invalid rank delta")
    if not p["trigger"]:
        full = (r["a_calls"], net(r, "a"), r["a_search"], r["a_read"], r["a_rank"]-hits,
                hits, r["d_pending"], r["ticket_input"])
        cols = ("calls", "net", "search", "read", "rank", "hits", "pending", "encoded")
        if tuple(p[c] for c in cols) != full:
            raise ValueError("Unchanged prefix is not the original complete draft")
    disabled = {"no_repetition": 1, "no_pressure": 2, "no_spending": 3, "no_plateau": 4}
    if p["trigger"] and disabled.get(POLICIES[p["policy"]]) == p["trigger"]:
        raise ValueError("Disabled switch fired")


def load(directory=HERE):
    columns = BASE_COLS.split()
    for arm in NAMES:
        columns.extend(arm+"_"+k for k in COMMON.split())
        if arm in ("d", "shadow"):
            columns.extend(arm+"_"+k for k in EXTRA.split())
    first = read(directory/"results.csv", columns)
    extra = read(directory/"supplement.csv", columns)
    if ([r["num"] for r in first] != list(range(1, 101)) or any(r["supplement"] for r in first)
            or Counter(r["hop"] for r in first) != {2: 34, 3: 33, 4: 33}
            or sum(r["overlap"] for r in first) != 17):
        raise ValueError("The cohort or stratum changed")
    if (len(extra) != 2 or not all(r["supplement"] and r["complete"] for r in extra)
            or {r["num"] for r in extra} != {r["num"] for r in first if not r["complete"]}):
        raise ValueError("Repair must replace missing answers only")
    for alt in extra:
        if any(alt[f] != first[alt["num"]-1][f] for f in ("hop", "overlap")):
            raise ValueError("Mismatched repair")
    table = {(r["num"], r["supplement"]): r for r in first+extra}
    for r in table.values():
        check_row(r)
        r["variants"] = {}
    for p in read(directory/"policies.csv", PATH_COLS):
        r = table[(p["num"], p["supplement"])]
        check_path(r, p)
        name = POLICIES[p["policy"]]
        if name in r["variants"]:
            raise ValueError("Duplicate stream")
        r["variants"][name] = p
    if any(set(r["variants"]) != set(POLICIES) for r in table.values()):
        raise ValueError("Incomplete policy grid")
    fields = "num supplement policy substring binary fallback possible".split()
    for x in read(directory/"feasibility.csv", fields):
        r = table[(x["num"], x["supplement"])]
        p = r["variants"][POLICIES[x["policy"]]]
        if "possible" in p or not p["pending"] or any(x[k] > 1 for k in fields[3:]):
            raise ValueError("An invalid packet was used for the scoring-only diagnostic")
        fallback = int(not p["trigger"] and r["a_em"])
        possible = int(bool(x["substring"] or (p["trigger"] and x["binary"]) or fallback))
        if x["fallback"] != fallback or x["possible"] != possible:
            raise ValueError("Inconsistent extraction ceiling")
        p.update({k: x[k] for k in fields[3:]})
    for r in table.values():
        if any(p["pending"] and "possible" not in p for p in r["variants"].values()):
            raise ValueError("Missing scoring-only diagnostic")
    repaired = {r["num"]: r for r in extra}
    return first, [repaired.get(r["num"], r) for r in first]


def arm_report(records, arm):
    def sums(k):
        return sum(r[arm+"_"+k] for r in records)

    def path(r, k):
        v = r["a_"+k] + (r[arm+"_"+k] if arm != "a" else 0)
        return v - (r["exact_hits"]+r["soft_hits"] if k == "rank" and arm in ("d", "shadow") else 0)

    sizes = [net(r, "a") + (net(r, arm) if arm != "a" else 0) for r in records]
    total = sum(sizes)
    values = {k: sum(path(r, k) for r in records) for k in COSTS}
    values["net"] = total
    values["miss"] = values["input"]-values["cached"]
    values["median"] = statistics.median(sizes)
    values["largest"] = max(sizes)
    values["top5_share"] = sum(sorted(sizes)[-5:])/total if total else 0
    return dict(correct=sums("em"), f1=statistics.mean(r[arm+"_f1"] for r in records),
                em=sums("em")/len(records), changed=sums("changed"),
                fixed=sum(r[arm+"_em"] > r["a_em"] for r in records),
                harmed=sum(r[arm+"_em"] < r["a_em"] for r in records),
                extra_net=0 if arm == "a" else sum(net(r, arm) for r in records),
                extra_calls=0 if arm == "a" else sums("calls"),
                extra_search=0 if arm == "a" else sums("search"),
                new_support=sums("new_support"), all_support=sums("all_support"),
                path=values)


def attribution(records):
    def count(*keys):
        return sum(all(r[k] for k in keys) for r in records)

    cols = ("complete old_invalid old_citation old_bare quote_failed quote_recovered quote_connected "
            "direct no_evidence expanded located proposal proposal_same proposal_correct "
            "recovered_before_search veto_repeated d_search d_read d_hit_support d_read_support "
            "d_new_support d_pending d_calls")
    info = {k: count(k) for k in cols.split()}
    info.update(status=dict(Counter(STATES[r["state"]] for r in records)),
                skips_correct=sum(r["a_em"] for r in records if r["direct"] or r["no_evidence"]),
                bare_located=count("old_bare", "quote_recovered"),
                bare_connected=count("old_bare", "quote_connected"),
                previously_invalid_now_complete=sum(r["old_invalid"] for r in records if r["state"] >= 4),
                newly_invalid=sum(r["state"] in (2, 3) and not r["old_invalid"] for r in records),
                exact_hits=sum(r["exact_hits"] for r in records),
                soft_hits=sum(r["soft_hits"] for r in records),
                checked_calls=sum(r["d_calls"] for r in records),
                proposal_on_wrong=sum(r["proposal"] for r in records if not r["a_em"]),
                correct_new_proposals=sum(r["proposal_correct"] for r in records if not r["a_em"]),
                incorrect_on_correct=sum(1 for r in records if r["proposal"] and r["a_em"]
                                         and not r["proposal_correct"]),
                draft_wrong_visible=sum(r["visible"] for r in records if not r["a_em"]),
                review_at_risk=count("d_pending", "a_em"),
                wrong_new_support=sum(r["d_new_support"] for r in records if not r["a_em"]))
    return info


def bound(records, policy):
    """Unknown answers remain unknown. Credit only a determined non-diverged path."""
    t = Counter()
    reasons = Counter()
    displaced = []
    for r in records:
        p = r["variants"][policy]
        cut = bool(p["trigger"])
        pending = p["pending"]
        if cut:
            reasons[STOPS[p["trigger"]]] += 1
        t["cuts"] += cut
        t["finish"] += int(cut and pending)
        t["recheck"] += int(not cut and pending)
        t["abstain"] += int(cut and not pending)
        t["pending"] += pending
        t["first_skipped"] += r["d_calls"] if cut else 0
        t["previously_correct"] += pending*r["a_em"]
        t["cut_correct"] += cut*r["a_em"]
        t["pending_visible"] += p["visible"]
        t["pending_wrong_visible"] += p["visible"]*(1-r["a_em"])
        t["possible"] += p.get("possible", 0)
        t["substring"] += p.get("substring", 0)
        t["can_fall_back"] += p.get("fallback", 0)
        t["known_correct"] += r["d_em"] if not cut and not pending else 0
        t["known_net"] += p["net"] + (0 if cut else net(r, "d"))
        t["draft_prefix_net"] += p["net"]
        t["old_draft_net"] += net(r, "a")
        t["old_fixed_net"] += net(r, "a")+net(r, "d")
        t["encoded"] += p["encoded"]
        displaced.append(net(r, "a")-p["net"])
        for k in ("search", "read", "rank", "calls"):
            t[k] += p[k]+(0 if cut else r["d_"+k])
        t["rank_hits"] += p["hits"]
    n = len(records)
    t.update(resolved=n-t["pending"], upper_correct=t["known_correct"]+t["pending"],
             max_output=512*t["pending"], with_pending_calls=t["calls"]+t["pending"],
             avoided_draft_net=sum(displaced), largest_avoided=max(displaced))
    t["illustration"] = t["known_net"]+t["encoded"]+t["max_output"]
    t["extraction_ceiling"] = t["known_correct"]+t["possible"]
    t["room_vs_draft"] = t["old_draft_net"]-t["known_net"]
    t["room_vs_fixed"] = t["old_fixed_net"]-t["known_net"]
    i = displaced.index(max(displaced))
    r = records[i]
    p = r["variants"][policy]
    t["largest_avoided_share"] = max(displaced)/sum(displaced) if sum(displaced) else 0
    t["other_avoided"] = sum(displaced)-max(displaced)
    t["other_room_vs_draft"] = (t["room_vs_draft"]-max(displaced)
                                + (net(r, "d") if not p["trigger"] else 0))
    t["other_illustrated_saving"] = (t["other_room_vs_draft"]-t["encoded"]+p["encoded"]
                                      - 512*(t["pending"]-p["pending"]))
    return dict(**t, reasons=dict(reasons))


def summarize(records, full=False):
    arms = {name: arm_report(records, arm) for arm, name in NAMES.items()}
    return dict(n=len(records), arms=arms, diagnostics=attribution(records),
                stream={policy: bound(records, policy) for policy in (POLICIES if full else ("main",))})


def report(directory=HERE):
    first, paired = load(directory)
    groups = dict(primary=first, strict=[r for r in first if not r["overlap"]],
                  complete=[r for r in first if r["complete"]], repaired=paired,
                  repaired_strict=[r for r in paired if not r["overlap"]],
                  pilot=first[:30], extension=first[30:])
    for hop in (2, 3, 4):
        groups["hop"+str(hop)] = [r for r in first if r["hop"] == hop]
    return {name: summarize(records, full=name in ("primary", "strict", "repaired"))
            for name, records in groups.items()}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
