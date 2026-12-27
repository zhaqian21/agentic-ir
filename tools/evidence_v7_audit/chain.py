"""Extra post-hoc checks using auxiliary labels only after all decisions are fixed."""
import csv
import json

from .report import DATA, FRESH, HISTORY, load, require

CHAIN = DATA.with_name("chain.csv")
COLUMNS = "arm num intermediates intermediate_answer has_alternative alternative_match".split()


def join(groups, path=CHAIN):
    data = {a: {} for a in groups}
    with path.open(encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == COLUMNS, "chain schema")
        for row in reader:
            require(set(row) == set(COLUMNS), "width")
            a, i = row["arm"], int(row["num"])
            require(a in groups and i in groups[a] and i not in data[a], (a, i))
            item = {k: int(row[k]) for k in COLUMNS[2:]}
            require(set(item.values()) <= {0, 1}, "flags")
            require(item["alternative_match"] <= item["has_alternative"], (a, i))
            r = groups[a][i]
            require(r["em"] + item["alternative_match"] <= 1, (a, i))
            data[a][i] = dict(r, **item)
    for a in groups:
        require(set(data[a]) == set(groups[a]), a)
    for arms in (FRESH, HISTORY):
        for i in data[arms[0]]:
            require(len({data[a][i]["has_alternative"] for a in arms}) == 1, i)
    return data


def score(data, arms, exclude_shared=False):
    indices = [i for i, r in data[arms[0]].items() if not exclude_shared or not r["shared"]]
    none = [i for i in indices if not any(data[a][i]["em"] for a in arms)]
    out = {"all_wrong": len(none), "all_wrong_never_visible": sum(
        not any(data[a][i]["visible"] for a in arms) for i in none)}
    for a in arms:
        rows = [data[a][i] for i in indices]
        misses = [r for r in rows if not r["em"]]
        gap = [r for r in misses if r["intermediates"] and not r["visible"]]
        out[a] = dict(
            n=len(rows), wrong=len(misses),
            all_intermediate=sum(r["intermediates"] for r in rows),
            wrong_missing_intermediate=sum(not r["intermediates"] for r in misses),
            wrong_missing_final=len(gap),
            missing_final_stages=[sum(r["stage"] == k for r in gap) for k in (2, 3, 4)],
            wrong_all_visible=sum(r["intermediates"] and r["visible"] for r in misses),
            draft_is_intermediate=sum(r["intermediate_answer"] for r in misses),
            alternatives_available=sum(r["has_alternative"] for r in rows),
            matches_alternative=sum(r["alternative_match"] for r in misses),
            strict_or_alternative=sum(r["em"] + r["alternative_match"] for r in rows))
    return out


def analyze(data):
    return dict(paired=score(data, FRESH), no_overlap=score(data, FRESH, True),
                history=score(data, HISTORY))


if __name__ == "__main__":
    print(json.dumps(analyze(join(load())), sort_keys=True, indent=2))
