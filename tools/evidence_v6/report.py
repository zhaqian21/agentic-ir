"""Reproduce descriptive summaries with Python's standard library."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
PRIMARY = ("v4", "v5", "v6")
ARMS = PRIMARY + ("no_bge", "no_probe", "no_pack", "no_coach", "no_memo")
STATES = ("linked", "mention", "conflict", "missing")


def load(name):
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        return [{k: (v if k == "arm" else float(v) if k.endswith("_ms") else int(v))
                 for k, v in row.items()} for row in csv.DictReader(stream)]


def totals(rows, fields):
    return {k: round(sum(t[k] for t in rows), 5) for k in fields.split()}


def pct(n, d):
    return round(100 * n / d, 4) if d else None


def work(t):
    return t["dispatched"] + t["direct"] + t["probes"]


def stats(rows, key):
    tracks = [r[key] for r in rows]
    out = totals(tracks, "calls input increment tail source_changes changed searches fetches "
                         "dispatched direct memo_search memo_fetch restored surface_changed "
                         "reject_skip listing_skip probes shown scanned probe_gold shown_gold "
                         "coach echo table literal supported used_docs used_gold extra_matches "
                         "extra_supported v5_diff v6_diff")
    out.update(
        n=len(rows), work=sum(map(work, tracks)),
        changed_vs_v4=sum(bool(r["changed"]) for r in tracks),
        changed_vs_v6=sum(bool(r["v6_diff"]) for r in tracks),
        unchanged_complete=sum(not r["partial"] and not r["source_changes"] for r in tracks),
        coverage=pct(mean(r["used_gold"]/r["gold"] for r in tracks), 1),
        recall=pct(mean(r["top10_gold"]/r["gold"] for r in tracks), 1))
    return out


def pair(rows, base, variant):
    left, right = stats(rows, base), stats(rows, variant)
    out = {}
    for metric in ("input", "increment", "work", "literal", "supported", "used_gold"):
        sign = 1 if metric in ("input", "increment", "work") else -1
        delta = (left[metric]-right[metric])*sign
        def value(r):
            return work(r) if metric == "work" else r[metric]
        changes = [(value(r[base])-value(r[variant]))*sign for r in rows]
        out[metric] = dict(improvement=delta, pct=pct(delta, left[metric]),
                           better=sum(x > 0 for x in changes), worse=sum(x < 0 for x in changes),
                           equal=changes.count(0))
    ratios = [100*(1-r[variant]["input"]/r[base]["input"]) for r in rows]
    out["median_saved_pct"] = round(median(ratios), 4)
    out["mean_saved_pct"] = round(mean(ratios), 4)
    out["coverage_delta_pp"] = round(right["coverage"]-left["coverage"], 4)
    return out


def sensitivity(rows, base, variant, draws=20000):
    clusters = defaultdict(list)
    for row in rows:
        clusters[row[base]["group"]].append(row)
    pool = []
    for group in clusters.values():
        a, b = stats(group, base), stats(group, variant)
        pool.append((len(group), a["input"], a["input"]-b["input"],
                     b["literal"]-a["literal"], b["supported"]-a["supported"],
                     a["work"], a["work"]-b["work"]))
    rng = Random(42)
    scores = defaultdict(list)
    for _ in range(draws):
        n, total, saved, literal, supported, tools, less = map(
            sum, zip(*rng.choices(pool, k=len(pool))))
        for metric, x in (("saved_pct", saved/total), ("literal_delta_pp", literal/n),
                          ("supported_delta_pp", supported/n), ("work_saved_pct", less/tools)):
            scores[metric].append(100*x)
    result = {"groups": len(pool)}
    for k, values in scores.items():
        values.sort()
        result[k] = [round(values[draws//40], 3), round(values[-draws//40-1], 3)]
    ordered = sorted(rows, key=lambda r: r[base]["input"]-r[variant]["input"], reverse=True)
    for drop in (1, 3, 5):
        result[f"saved_pct_excluding_top_{drop}"] = pair(ordered[drop:], base, variant)["input"]["pct"]
    return result


def predictions(q):
    good = [r for r in q if r["valid"]]
    zero = sum(r["zero"] for r in good)
    out = dict(searches=len(q), valid=len(good), zero=zero, unclassified=len(q)-len(good))
    for name in ("all", "exact", "alias", "lexical", "dense", "semantic", "protected",
                 "repeat", "stalled"):
        def selected(t):
            if name == "all":
                return True
            if name == "lexical":
                return t["exact"] or t["alias"]
            return t[name]
        part = [r for r in good if selected(r)]
        counts = totals(part, "zero new_docs changed_windows new_support links")
        counts["invalid"] = sum(not r["valid"] and selected(r) for r in q)
        counts["count"] = len(part)
        counts["new_doc_searches"] = sum(bool(r["new_docs"]) for r in part)
        counts["first_support_searches"] = sum(bool(r["new_support"]) for r in part)
        counts["old_doc_new_text"] = sum(not r["new_docs"] and bool(r["changed_windows"]) for r in part)
        counts["links_added"] = sum(bool(r["links"]) for r in part)
        counts["zero_precision_pct"] = pct(counts["zero"], len(part))
        counts["zero_recall_pct"] = pct(counts["zero"], zero)
        assert counts["zero"]+counts["new_doc_searches"]+counts["old_doc_new_text"] == len(part)
        out[name] = counts
    return out


def checks(rows):
    """Errors are historical non-EMs. This is a flag audit, never new accuracy."""
    errors, exact = [totals([x for x in rows if x["correct"] == k],
                            " ".join(STATES) + " source_identical linked_on_support") for k in (0, 1)]
    ne, nc = [sum(t[s] for s in STATES) for t in (errors, exact)]
    result = dict(errors=errors, exact=exact, error_count=ne, correct_count=nc)
    for label, flags in (("absence", ["missing"]), ("review", ["missing", "conflict"]),
                         ("require_link", ["missing", "conflict", "mention"])):
        tp, fp = [sum(t[x] for x in flags) for t in (errors, exact)]
        result[label] = dict(flagged=tp+fp, errors_found=tp, false_alerts=fp, errors_unflagged=ne-tp,
                             precision_pct=pct(tp, tp+fp), error_recall_pct=pct(tp, ne),
                             false_alert_pct=pct(fp, nc))
    return result


def report():
    by_num = defaultdict(dict)
    for r in load("tracks.csv"):
        assert r["arm"] in ARMS and r["arm"] not in by_num[r["num"]]
        assert r["searches"] == r["dispatched"]+r["memo_search"]+r["reject_skip"]+r["listing_skip"]
        assert r["fetches"] == r["direct"]+r["memo_fetch"]
        assert r["shown"] <= r["probes"] <= 1
        assert r["supported"] <= r["literal"] <= 1
        by_num[r["num"]][r["arm"]] = r
    assert sorted(by_num) == list(range(1, 101))
    rows = list(by_num.values())
    for r in rows:
        assert set(r) == set(ARMS)
        for k in ("group", "hop", "partial", "calls", "searches", "fetches", "gold", "top10_gold"):
            assert len({v[k] for v in r.values()}) == 1
        assert not r["no_memo"]["v6_diff"]
    assert Counter(r["v4"]["hop"] for r in rows) == {2: 34, 3: 33, 4: 33}
    full = [r for r in rows if not r["v4"]["partial"]]
    assert len(full) == 98
    queries = load("queries.csv")
    verdicts = load("assessments.csv")
    rerun = load("execution.csv")
    assert len(queries) == 900 and len(rerun) == 100 and len(verdicts) == 18
    assert Counter(r["num"] for r in queries) == Counter(
        {n: r["v4"]["searches"] for n, r in by_num.items()})
    for q in queries:
        assert sum(q[k] for k in ("exact", "alias", "semantic", "protected", "fresh", "unparsed")) == 1
        assert q["repeat"] == q["alias"]+q["exact"]+q["semantic"]
        assert q["stalled"] <= q["zero"] <= q["valid"]
    assert {t["num"] for t in rerun} == set(by_num)
    primary = {a: stats(rows, a) for a in ARMS}
    assert primary["v4"]["input"] == 12284303 and primary["v5"]["input"] == 11329387
    assert primary["v4"]["calls"] == 1280
    assert primary["v4"]["work"] == 1175 and primary["v5"]["work"] == 1239
    audits = {a: checks([t for t in verdicts if t["arm"] == a]) for a in PRIMARY}
    assert all(t["error_count"] == 75 and t["correct_count"] == 23 for t in audits.values())
    for t in rerun:
        if not t["drift"]:
            assert all(t[a+"_input"] == by_num[t["num"]][a]["input"] for a in PRIMARY)
    split = {"complete": full}
    for h in (2, 3, 4):
        split[f"hop{h}"] = [r for r in rows if r["v4"]["hop"] == h]
    return dict(arms=primary,
                paired={a: pair(rows, a, "v6") for a in ("v4", "v5")},
                sensitivity={a: sensitivity(rows, a, "v6") for a in ("v4", "v5")},
                subsets={k: {a: stats(v, a) for a in PRIMARY} for k, v in split.items()},
                predictions=predictions(queries), checks=audits,
                execution=totals(rerun, "exact soft drift v4_input v5_input v6_input v4_ms v5_ms v6_ms"))


def performance():
    """Independent timing trials, with a separate post-hoc execution check."""
    rows = load("runtime.csv")
    primary = [r for r in load("tracks.csv") if r["arm"] == "v6"]
    assert len(rows) == len(primary) == 100
    for t, p in zip(rows, primary, strict=True):
        assert t["num"] == p["num"] and t["steps"] == p["calls"]
        assert t["classified"] == t["audit_calls"] <= p["searches"]
        assert t["routed_calls"] <= t["audit_calls"]
        assert t["complete"] + p["partial"] == 1
    out = totals(rows, "steps classified repeats complete v4_second_ms v5_second_ms v6_second_ms "
                       "audit_ms audit_encoding_ms audit_calls audit_new_surfaces "
                       "routed_ms routed_encoding_ms routed_calls routed_new_surfaces")
    out["loop_saving_pct"] = pct(out["audit_ms"]-out["routed_ms"], out["audit_ms"])
    out["surface_saving_pct"] = pct(out["audit_new_surfaces"]-out["routed_new_surfaces"],
                                    out["audit_new_surfaces"])
    return out


if __name__ == "__main__":
    print(json.dumps(dict(report(), performance=performance()), indent=2))
