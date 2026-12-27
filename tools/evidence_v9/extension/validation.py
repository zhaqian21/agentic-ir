"""Summarize the archived V9 proposal and validation flags without exposing any text."""
from collections import Counter
import csv
import json
from pathlib import Path

from . import results as panel

TABLE = Path(__file__).with_name("validation.csv")
PROPOSALS = ("model_gap", "model_answer", "model_open", "bad_json")
INVALID = ("bad_json", "premise_citation", "unlinked_premise", "incomplete_plan")
REASONS = ("unproven_anchor", "no_confirmed_link", "unfocused")
DETAIL = ("source_not_exact", "value_not_exact", "value_equals_entire_quote", "no_context")
FIELDS = ("num", *PROPOSALS, *INVALID[1:], *REASONS, *DETAIL)


def validate(flags, row):
    if set(flags) != set(FIELDS) or flags["num"] != row["num"]:
        raise ValueError("Unmatched validation row")
    if any(flags[k] not in (0, 1) for k in FIELDS[1:]):
        raise ValueError("Flags must be binary")
    if sum(flags[k] for k in PROPOSALS) != row["a_ok"]:
        raise ValueError("Missing or redundant model proposal")
    if sum(flags[k] for k in INVALID) != row["c_invalid"]:
        raise ValueError("Inconsistent reason for rejection")
    if sum(flags[k] for k in REASONS) != row["c_skip"]:
        raise ValueError("Inconsistent search decision")
    if int(any(flags[k] for k in DETAIL)) != flags["premise_citation"]:
        raise ValueError("Invalid citation detail")
    if row["c_gap"] > flags["model_gap"] or row["c_first_answer"] > flags["model_answer"]:
        raise ValueError("First-pass output mismatch")


def load():
    with TABLE.open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Unknown validation columns")
        data = [{k: int(v) for k, v in r.items()} for r in reader]
    if [r["num"] for r in data] != list(range(1, 101)):
        raise ValueError("Validation rows must be ordered")
    return data


def summarize(rows, flags):
    totals = Counter()
    for row in rows:
        record = flags[row["num"]-1]
        validate(record, row)
        totals.update({k: record[k] for k in FIELDS[1:]})
        if record["premise_citation"]:
            totals["all_sources_exact"] += 1 - record["source_not_exact"]
            totals["only_same_value_quote"] += int(
                record["value_equals_entire_quote"] and sum(record[k] for k in DETAIL) == 1)
            totals["blocked_answer_proposals"] += record["model_answer"]
    return dict(n=len(rows), submitted=sum(r["a_ok"] for r in rows), **dict(totals))


def report():
    data = load()
    pilot = panel.base.load()
    new = panel.load()
    rows = pilot + new
    return dict(primary=summarize(rows, data), extension=summarize(new, data),
                strict=summarize([r for r in rows if not r.get("held_overlap")], data))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, sort_keys=True))
