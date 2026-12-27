"""Reconcile paired fresh continuations at the five frozen BM25 decisions."""
import csv
import json
from pathlib import Path
from statistics import mean


TABLE = Path(__file__).with_name("repeats.csv")
FORKS = {27: 3, 45: 7, 63: 5, 64: 2, 74: 4}
ARMS = ("bm25", "v2")
ROUNDS = (1, 2)


def load(path=TABLE):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _totals(rows):
    fields = ("em", "grounded_em", "calls", "new_calls", "prompt", "cached", "output", "prefix_net")
    total = {f: sum(r[f] for r in rows) for f in fields}
    net = total["prompt"] - total["cached"] + total["output"]
    return dict(total, n=len(rows), net=net, logical_net=net + total["prefix_net"],
                f1=mean(r["f1"] for r in rows), recall10=mean(r["recall10"] for r in rows))


def summarize(records):
    """Only new requests count toward net. Each original prefix served four continuations."""
    pairs, shared = {}, {}
    for record in records:
        arm = record["arm"]
        row = {k: (float(v) if k in ("f1", "recall10") else int(v))
               for k, v in record.items() if k != "arm"}
        q, k = row["num"], row["repeat"]
        if q not in FORKS or k not in ROUNDS or arm not in ARMS or (q, k, arm) in pairs:
            raise ValueError("Unexpected or duplicate episode")
        if not (row["fork"] == FORKS[q] < row["calls"] <= 100
                and row["calls"] == row["fork"] + row["new_calls"]
                and 0 < row["prefix_net"] == shared.setdefault(q, row["prefix_net"])):
            raise ValueError("Prefix or call count mismatch")
        if not (0 <= row["grounded_em"] <= row["em"] <= 1
                and all(0 <= row[f] <= 1 for f in ("f1", "recall10"))
                and (row["first_literal"] == 0 or 0 < row["first_literal"] < row["calls"])
                and 0 <= row["cached"] <= row["prompt"] and row["prompt"] > 0 and row["output"] >= 0):
            raise ValueError("Invalid score, evidence step or usage")
        pairs[q, k, arm] = row
    if len(pairs) != len(FORKS) * len(ROUNDS) * len(ARMS):
        raise ValueError("Incomplete set of repeats")

    def by_arm(questions, rounds):
        return {a: _totals([pairs[q, k, a] for q in questions for k in rounds]) for a in ARMS}

    delta = [pairs[q, k, "v2"]["em"] - pairs[q, k, "bm25"]["em"] for q in FORKS for k in ROUNDS]
    arms = by_arm(FORKS, ROUNDS)
    return dict(questions=len(FORKS), pairs=len(delta), wins=delta.count(1), losses=delta.count(-1),
                ties=delta.count(0), arms=arms, new_net=sum(r["net"] for r in arms.values()),
                rounds={k: by_arm(FORKS, [k]) for k in ROUNDS},
                by_question={q: by_arm([q], ROUNDS) for q in FORKS})


if __name__ == "__main__":
    print(json.dumps(summarize(load()), indent=2))
