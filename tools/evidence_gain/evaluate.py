"""Reproduce the development analysis using numeric tables only. No model service."""
from __future__ import annotations

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from .model import MIN_MARGIN, Model, fit, target
from .signals import FEATURES
from .search import SEARCH_FEATURES

HERE = Path(__file__).resolve().parent
ARMS = ("bm25", "bge", "fused")
QUERY = ("useful_search", "search_clue", "new_support", "search_known")
LABELS = ("useful_read", "read_clue", "useful_search", "search_clue", "nonempty",
          "supporting", "new_support", "read_known", "search_known")


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["num"], r["arm"], r["call"]


def parse(row, names, labels):
    r = {k: int(row[k]) for k in ("num", "call", *labels)}
    r["arm"] = row["arm"]
    r["first"] = int(row.get("first", 0))
    r["features"] = tuple(float(row[k]) for k in names)
    if not 1 <= r["num"] <= 100 or not 2 <= r["call"] < 100 or r["arm"] not in ARMS:
        raise ValueError("Invalid question or action key")
    if (any(r[k] not in (0, 1) for k in (*labels, "first"))
            or any(not isfinite(x) or abs(x) > 1 for x in r["features"])):
        raise ValueError("Invalid label or feature")
    if max(r["new_support"], r["search_clue"]) > r["useful_search"]:
        raise ValueError("Inconsistent search labels")
    return r


def load_inputs(root=HERE):
    search = [parse(r, SEARCH_FEATURES, QUERY) for r in table(root / "queries.csv")]
    index = {key(r): r for r in search}
    if len(index) != len(search):
        raise ValueError("Duplicate search")
    pairs, previous = [], {}
    for row in table(root / "opportunities.csv"):
        r = parse(row, FEATURES, LABELS)
        q, arm, n = key(r)
        if n <= previous.get((q, arm), 0) or r["first"] != int((q, arm) not in previous):
            raise ValueError("Invalid first nomination, repeated or out of order")
        previous[q, arm] = n
        if not r["read_clue"] <= r["useful_read"] <= min(r["supporting"], r["nonempty"]):
            raise ValueError("Inconsistent read outcome")
        other = index.get(key(r))
        if other is None or any(other[f] != r[f] for f in QUERY):
            raise ValueError("Unmatched reference search")
        r["search_features"] = other["features"]
        r["protect"] = "" if row["protect"] == "none" else row["protect"]
        if bool(r["protect"]) != bool(r["features"][FEATURES.index("new_focus")]):
            raise ValueError("Protection flag disagrees with observed signals")
        pairs.append(r)
    return pairs, search


def split(pairs, searches, held):
    """All three retrievers and all earlier/later decisions of a question move together."""
    return ([r for r in pairs if r["num"] != held], [r for r in searches if r["num"] != held])


def predict(model, r):
    return model.evaluate(r["protect"], r["features"], r["search_features"])


def leave_one_out(pairs, searches):
    held_models, results = {}, []
    for r in pairs:
        if not r["first"]:
            continue
        q = r["num"]
        if q not in held_models:
            held_models[q] = fit(*split(pairs, searches, q))
        results.append((r, predict(held_models[q], r)))
    return held_models, results


RULES = {
    "reference": lambda r, d: False,
    "v1": lambda r, d: True,
    "guard_only": lambda r, d: not r["protect"],
    "score_only": lambda r, d: d.gain > MIN_MARGIN,
    "v2": lambda r, d: d.change,
}


def actions(results, rule):
    reads = [r for r, d in results if rule(r, d)]
    keeps = [r for r, d in results if not rule(r, d)]
    return {
        "candidates": len(results), "reads": len(reads),
        "empty": sum(1 - r["nonempty"] for r in reads),
        "support_text": sum(r["nonempty"] * r["supporting"] for r in reads),
        "novel_support_text": sum(r["useful_read"] for r in reads),
        "read_clues": sum(r["read_clue"] for r in reads),
        "new_support_searches_kept": sum(r["new_support"] for r in keeps),
        "search_clues": sum(r["search_clue"] for r in keeps),
        "combined_value": sum(target(r, "read") for r in reads) + sum(target(r, "search") for r in keeps),
    }


def prediction_error(results):
    """The constant control also excludes every row of the current question."""
    output = {}
    for head in ("read", "search", "empty"):
        valid = [(r, d) for r, d in results if r.get(head + "_known", True)]
        truth = [1 - r["nonempty"] if head == "empty" else target(r, head) for r, _ in valid]
        control = [mean(y for y, (other, _) in zip(truth, valid) if other["num"] != row["num"])
                   for row, _ in valid]
        output[head] = {
            "n": len(truth),
            "constant_mse": mean((y - base) ** 2 for y, base in zip(truth, control)),
            "model_mse": mean((y - getattr(d, head)) ** 2 for y, (_, d) in zip(truth, valid)),
        }
    return output


def endpoints(raw, results):
    """Join endpoints only after freezing the decisions. No unseen answer is imputed."""
    branches = {r["num"]: (r, d) for r, d in results if r["arm"] == "bm25"}
    pairs = {}
    for path in raw:
        n, arm, call = int(path["num"]), path["arm"], int(path["call"])
        if arm not in ("bm25", "policy") or arm in pairs.setdefault(n, {}):
            raise ValueError("Invalid or duplicate path")
        if call != (branches[n][0]["call"] if n in branches else 0):
            raise ValueError("Path does not match the first decision point")
        values = {k: int(path[k]) for k in ("em", "grounded_em", "net", "raw", "calls")}
        values.update({k: float(path[k]) for k in ("f1", "recall10")})
        if (not 0 <= values["grounded_em"] <= values["em"] <= 1
                or not 0 <= values["f1"] <= 1 or not 0 <= values["recall10"] <= 1
                or not 0 < values["net"] <= values["raw"] or not call < values["calls"] <= 100):
            raise ValueError("Invalid path metric")
        pairs[n][arm] = values
    if set(pairs) != set(range(1, 101)) or any(len(p) != 2 for p in pairs.values()):
        raise ValueError("Incomplete paths")
    if any(p["bm25"] != p["policy"] for n, p in pairs.items() if n not in branches):
        raise ValueError("Unchanged paths must be identical")
    out = {}
    for name, rule in RULES.items():
        selected = sorted(n for n, pair in branches.items() if rule(*pair))
        rows = [p["policy" if n in selected else "bm25"] for n, p in pairs.items()]
        out[name] = {
            "selected": selected,
            **{k: sum(row[k] for row in rows) for k in ("em", "grounded_em", "calls", "net", "raw")},
            **{k: mean(row[k] for row in rows) for k in ("f1", "recall10")},
        }
    return out


def summarize(root=HERE, model_path=None):
    pairs, searches = load_inputs(root)
    released = fit(pairs, searches)
    if model_path is not None:
        frozen = Model.load(model_path)
        for name in ("read", "search", "empty"):
            if any(abs(a - b) > 1e-8 for a, b in zip(getattr(released, name), getattr(frozen, name))):
                raise ValueError("Frozen coefficients do not match the training data")
        released = frozen
    models, results = leave_one_out(pairs, searches)
    groups = {"all": results, **{arm: [(r, d) for r, d in results if r["arm"] == arm] for arm in ARMS}}
    return {
        "training": dict(pairs=len(pairs), pair_questions=len(models), searches=len(searches),
                         search_questions=len({r["num"] for r in searches})),
        "error": prediction_error(results),
        "actions": {group: {name: actions(subset, rule) for name, rule in RULES.items()}
                    for group, subset in groups.items()},
        "bm25_paths": endpoints(table(root / "paths.csv"), results),
        "released_vs_crossfit_disagreements":
            [(r["arm"], r["num"]) for r, d in results if predict(released, r).change != d.change],
    }


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2))
