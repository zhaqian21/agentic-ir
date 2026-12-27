"""Recompute the 100-question experiment from the frozen pilot and the new numeric rows."""
from collections import Counter
import csv
import json
from pathlib import Path

from .. import results as base
from ..expand import QUOTAS

TABLE = Path(__file__).with_name("results.csv")
EXTRA = TABLE.with_name("supplement.csv")
META = ["held_overlap", "pilot_overlap"]
FIELDS = base.FIELDS + META


def validate(r):
    if set(r) != set(FIELDS) or not 31 <= r["num"] <= 100:
        raise ValueError("Invalid extension columns or position")
    base.validate({k: r[k] for k in base.FIELDS}, max_num=100)
    if not 0 <= r["pilot_overlap"] <= r["shared"]:
        raise ValueError("Impossible pilot overlap")
    if not 0 <= r["held_overlap"] <= min(r["shared"], r["hop"]-1):
        raise ValueError("Impossible overlap with reserved items")
    if r["held_overlap"] and r["hop"] != 4:
        raise ValueError("Only four-hop items may reuse an exposed component")
    if r["held_overlap"] + r["pilot_overlap"] > r["shared"]:
        raise ValueError("Pilot components must be disjoint from reserved items")


def load(path=TABLE, *, supplement=False):
    columns = FIELDS + (["recovered_field"] if supplement else [])
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise ValueError("Unexpected schema")
        rows = [{k: (float(v) if k.endswith("_f1") else int(v)) for k, v in row.items()}
                for row in reader]
    for r in rows:
        validate({k: r[k] for k in FIELDS})
        if supplement and r['recovered_field'] not in (0, 1):
            raise ValueError('Unknown recovery type')
    if supplement:
        if not rows or not all(r["a_ok"] for r in rows):
            raise ValueError("Invalid recovery record")
    elif (sorted(r["num"] for r in rows) != list(range(31, 101)) or
          Counter(r["hop"] for r in rows) != QUOTAS or
          sum(bool(r["held_overlap"]) for r in rows) != 17):
        raise ValueError("Unexpected extension sample")
    return rows


def totals(rows):
    result = base.summary(rows)
    if not rows:
        return result
    return {**{k: result["physical"][k] for k in ("calls", "input", "cached", "miss", "output", "net")},
            **{k: result["counts"]["physical_"+k] for k in ("search", "read", "rank")}}


def aggregate(rows):
    result = base.analyze(rows)
    result["decision_groups"] = base.breakdown(rows)
    costly = sorted(rows, key=lambda r: (-base.net(r, "a"), r["num"]))
    result["draft_cost_concentration"] = {
        str(n): dict(net=sum(base.net(r, "a") for r in costly[:n]),
                     correct=sum(r["a_em"] for r in costly[:n]),
                     search=sum(r["search"] for r in costly[:n]))
        for n in (1, 5, 10) if n <= len(rows)
    }
    return result


def panels():
    pilot, pilot_extra = base.load(), base.load(base.EXTRA, True)
    new = load()
    extra = load(EXTRA, supplement=True) if EXTRA.exists() else []
    primary = pilot+new
    strict = [r for r in primary if not r.get("held_overlap")]
    rest = [r for r in primary if r.get("held_overlap")]
    if Counter(r["hop"] for r in strict) != {2: 34, 3: 33, 4: 16}:
        raise ValueError("Invalid strict partition")
    derived = base.combine(new, extra)
    repeated = []
    for old, restored in zip(new, derived, strict=True):
        if old is restored:
            continue
        if any(old[k] != restored[k] for k in META):
            raise ValueError("Mismatched subquestion membership")
        if not restored["recovered_field"]:
            # An empty answer tag was independently retried. Count both generations.
            repeated.append(old)
            continue
        # A clipped nonempty terminal field can be reviewed from its original trace.
        if any(old["a_"+k] != restored["a_"+k] for k in base.COST):
            raise ValueError("Different draft charges in extension recovery")
        if any(old[k] != restored[k] for k in ("search", "read", "exact", "soft")):
            raise ValueError("Recovery must reuse the original retrieval")
    paired = base.combine(pilot, pilot_extra) + derived
    return dict(primary=aggregate(primary), extension=aggregate(new), pilot=aggregate(pilot),
                strict=aggregate(strict), strict_new=aggregate(strict[30:]),
                previously_exposed=aggregate(rest), sensitivity=aggregate(paired),
                sensitivity_strict=aggregate([r for r in paired if not r.get("held_overlap")]),
                confirmed=dict(pilot=totals(pilot+pilot_extra), extension=totals(derived+repeated),
                               all=totals(pilot+pilot_extra+derived+repeated)))


if __name__ == "__main__":
    print(json.dumps(panels(), indent=2, sort_keys=True, allow_nan=False))
