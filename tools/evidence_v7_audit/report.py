"""Recalculate the pre-V7 diagnostics from anonymized counts. Standard library only."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

FRESH = ("stock", "fix", "v4", "v5", "v6")
HISTORY = ("bm25", "bge", "fused")
READS = ("first", "bridge")
PACKETS = ("topic", "mixed")
FIELDS = (
    "arm num hop shared em f1 recall10 net all_support reachable listed read_target "
    "visible from_support predicted non_title extra short stage "
    "stock_first_other fix_first_other stock_raw_other fix_raw_other "
    "prompt_edit repair redirect probes excerpts advice flagged sent empty read_ops rankings "
    "raw plain trimmed display_lost display_added same "
    "first_read first_cost first_gold first_adds first_adds_gold "
    "bridge_read bridge_cost bridge_gold bridge_adds bridge_adds_gold "
    "topic_tokens topic_target topic_source topic_draft mixed_tokens mixed_target mixed_source mixed_draft"
).split()
RATES = {"f1", "recall10"}
COUNTS = set((
    "num hop net stage repair redirect probes excerpts advice sent empty read_ops rankings "
    "trimmed first_cost bridge_cost topic_tokens mixed_tokens"
).split())
DATA = Path(__file__).with_name("cases.csv")


def require(ok, key):
    if not ok:
        raise ValueError(str(key))


def validate(r):
    key = (r["arm"], r["num"])
    require(r["arm"] in FRESH + HISTORY and r["hop"] in (2, 3, 4), key)
    require(r["num"] > 0 and r["net"] > 0, key)
    for k in FIELDS[1:]:
        if k in COUNTS:
            require(r[k] >= 0, (key, k))
        elif k in RATES:
            require(0 <= r[k] <= 1, (key, k))
        else:
            require(r[k] in (0, 1), (key, k))
    require(r["from_support"] <= r["visible"] and r["non_title"] <= r["predicted"], key)
    require(r["read_target"] <= r["listed"] <= r["reachable"], key)
    require(r["plain"] <= r["raw"], key)
    # Dispatch instrumentation was only enabled in the fresh runs.
    if r["arm"] in FRESH:
        require(r["empty"] <= r["sent"], key)
    else:
        require(not any(r[k] for k in ("sent", "read_ops", "rankings", "flagged")), key)
    require(r["extra"] + r["short"] + r["em"] <= 1, key)
    require(not r["em"] or r["f1"] == 1, key)
    stage = (0 if r["em"] else 1 if r["visible"] else 2 if r["listed"]
             else 3 if r["reachable"] else 4)
    require(r["stage"] == stage, key)
    require(r["same"] <= r["bridge_read"] <= r["first_read"], key)
    for p in READS:
        read, cost, gold, adds, source = (r[p+"_"+s] for s in ("read", "cost", "gold", "adds", "adds_gold"))
        require(bool(cost) == bool(read) and gold <= read and adds <= read, key)
        require(source == adds * gold and (not adds or stage >= 2), key)
    for p in PACKETS:
        require(r[p+"_tokens"] <= 512 and r[p+"_draft"] <= r["predicted"], key)
        require(r[p+"_source"] <= r[p+"_target"] <= r["visible"], key)
        require(r[p+"_source"] <= r["from_support"], key)


def load(path=DATA):
    groups = {a: {} for a in FRESH + HISTORY}
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == FIELDS, "schema")
        for record in reader:
            require(set(record) == set(FIELDS), "width")
            row = {k: v if k == "arm" else float(v) if k in RATES else int(v)
                   for k, v in record.items()}
            validate(row)
            g = groups[row["arm"]]
            require(row["num"] not in g, "duplicate")
            g[row["num"]] = row
    for arms, expected in ((FRESH, set(range(1, 31)) - {21}), (HISTORY, set(range(1, 101)))):
        for a in arms:
            require(set(groups[a]) == expected, a)
        for i in expected:
            for k in ("hop", "shared", "reachable"):
                require(len({groups[a][i][k] for a in arms}) == 1, (i, k))
    return groups


def paired_p(wins, losses):
    """Exact two-sided McNemar tail, conditional on the number of discordant pairs."""
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)


def summarize(rows):
    rows = list(rows)
    def total(k, subset=rows):
        return sum(r[k] for r in subset)

    hits = [r for r in rows if r["em"]]
    misses = [r for r in rows if not r["em"]]
    visible_miss = [r for r in misses if r["visible"]]
    visible_hit = [r for r in hits if r["predicted"]]
    both_read = [r for r in rows if r["bridge_read"]]
    result = dict(n=len(rows), correct=len(hits), net=total("net"),
                  f1=mean(r["f1"] for r in rows), recall10=mean(r["recall10"] for r in rows),
                  stages=[sum(r["stage"] == i for r in rows) for i in range(5)],
                  all_support_correct=total("all_support", hits),
                  correct_visible=total("visible", hits),
                  correct_from_support=total("from_support", hits),
                  page_already_opened=sum(r["stage"] == 2 and r["read_target"] for r in rows),
                  visible_miss_counts={k: total(k, visible_miss)
                                       for k in ("extra", "short", "from_support", "non_title", "flagged")},
                  correct_locatable=len(visible_hit), first_on_common=total("first_adds", both_read),
                  first_gold_common=total("first_gold", both_read),
                  first_source_common=total("first_adds_gold", both_read),
                  first_cost_common=total("first_cost", both_read))
    for k in ("all_support visible from_support extra short raw plain trimmed display_lost display_added "
              "same first_read first_cost first_gold first_adds first_adds_gold bridge_read bridge_cost "
              "bridge_gold bridge_adds bridge_adds_gold").split():
        result[k] = total(k)
    if rows[0]["arm"] in FRESH:
        for k in ("stock_first_other fix_first_other stock_raw_other fix_raw_other prompt_edit repair "
                  "redirect probes excerpts advice flagged sent empty read_ops rankings").split():
            result[k] = total(k)
        result["flagged_correct"] = total("flagged", hits)
        result["redirected_questions"] = sum(r["redirect"] > 0 for r in rows)
    result["candidate"] = {
        name: [sum(r["predicted"]+r["non_title"] == i for r in subset) for subset in (hits, misses)]
        for i, name in enumerate(("absent", "title_only", "in_passage"))}
    separate = [r for r in visible_miss if not (r["extra"] or r["short"])]
    for p in PACKETS:
        result[p] = dict(tokens=total(p+"_tokens"), target=total(p+"_target", visible_miss),
                         source=total(p+"_source", visible_miss),
                         both=sum(r[p+"_target"] * r[p+"_draft"] for r in visible_miss),
                         separate_n=len(separate),
                         separate_both=sum(r[p+"_target"] * r[p+"_draft"] for r in separate),
                         correct_retained=total(p+"_draft", visible_hit))
    return result


def compare(reference, variant):
    require(set(reference) == set(variant), "unpaired")
    pairs = [(reference[i], variant[i]) for i in reference]
    wins = [b for a, b in pairs if a["em"] < b["em"]]
    losses = [b for a, b in pairs if a["em"] > b["em"]]
    delta = [b["net"]-a["net"] for a, b in pairs]
    result = dict(wins=len(wins), losses=len(losses), p=paired_p(len(wins), len(losses)),
                  loss_profile={k: sum(r[k] for r in losses) for k in
                                ("visible", "from_support", "non_title", "flagged", "redirect", "repair",
                                 "stock_first_other", "stock_raw_other")},
                  delta_net=sum(delta), cheaper=sum(d < 0 for d in delta), median_delta=median(delta),
                  leave_one_out=[sum(delta)-max(delta), sum(delta)-min(delta)])
    for k in ("visible", "all_support", "from_support"):
        newly = [(a, b) for a, b in pairs if a[k] < b[k]]
        result[k] = dict(new=len(newly), lost=sum(a[k] > b[k] for a, b in pairs),
                         already_correct=sum(a["em"] for a, _ in newly),
                         newly_correct=sum(b["em"] > a["em"] for a, b in newly))
    return result


def analyze(groups):
    report = {}
    for name, arms in (("paired", FRESH), ("no_overlap", FRESH), ("history", HISTORY)):
        data = {a: {i: r for i, r in groups[a].items() if name != "no_overlap" or not r["shared"]}
                for a in arms}
        indices = set(data[arms[0]])
        require(all(set(data[a]) == indices for a in arms), name)
        agreement = Counter(sum(data[a][i]["em"] for a in arms) for i in indices)
        section = dict(arms={a: summarize(data[a].values()) for a in arms},
                       all_wrong=agreement[0], all_correct=agreement[len(arms)],
                       unique_bridge_adds=sum(any(data[a][i]["bridge_adds"] for a in arms)
                                              for i in indices))
        if arms == FRESH:
            section["pairs"] = {b+"-"+a: compare(data[a], data[b])
                                for j, a in enumerate(arms) for b in arms[j+1:]}
        report[name] = section
    return report


if __name__ == "__main__":
    print(json.dumps(analyze(load()), indent=2, sort_keys=True, allow_nan=False))
