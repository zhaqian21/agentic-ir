"""Freeze a MuSiQue Structured evaluation and allocate disjoint work by question ID."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

PILOT = (
    "musique_structured__2hop__809096_491515",
    "musique_structured__3hop1__483634_720378_15538",
    "musique_structured__4hop1__9007_698949_157828_162309",
)
HOPS = {2: 1244, 3: 760, 4: 405}
DIGESTS = {
    "queries.jsonl": "3943bcad27f145796426337a367674f0428ccb4daf893cbb64c53253a6404a0b",
    "corpus.jsonl": "72eb3c0d9b89780b8b364dbbd6929bdce1c7e4a4f2366f4014087695c4b3b1ce",
    "qrels/test.tsv": "b68aa33bc8f5140c33f0c714dd91655edf977e56db35a66bf27579a4c5d0ea93",
}
MEMBERSHIP = "21537199746f750231ddeeb8856c854fd718286c95e159003aefadb4c5928064"


def sha(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def serialize(ids: list[str]) -> bytes:
    return ("\n".join(ids) + "\n").encode()


def hop(qid: str) -> int:
    return int(qid.split("__")[1][0])


def load_cohort(data: Path) -> dict:
    for name, expected in DIGESTS.items():
        if sha(data / name) != expected:
            raise ValueError(f"Snapshot changed: {name}")
    cohort = {}
    with (data / "queries.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            obj = json.loads(line)
            key = "musique_structured__" + obj["_id"]
            if key in cohort:
                raise ValueError("Duplicate question ID")
            cohort[key] = obj
    if Counter(map(hop, cohort)) != HOPS:
        raise ValueError("Unexpected hop distribution")
    if hashlib.sha256(serialize(sorted(cohort))).hexdigest() != MEMBERSHIP:
        raise ValueError("Unexpected set of questions")
    for row in cohort.values():
        row["supports"] = set()
    with (data / "qrels/test.tsv").open(encoding="utf-8") as fp:
        for link in csv.DictReader(fp, delimiter="\t"):
            if float(link["score"]) > 0:
                qid = "musique_structured__" + link["query-id"]
                cohort[qid]["supports"].add(link["corpus-id"])
    if not all(q["supports"] for q in cohort.values()):
        raise ValueError("Missing support document")
    return cohort


def paired(ids: list[str]) -> dict[str, list[str]]:
    """Final 100 fully paired questions from the earlier retrieval comparison."""
    path = Path(__file__).with_name("paired.ids")
    cohort = path.read_text(encoding="ascii").splitlines()
    digest = hashlib.sha256(serialize(cohort)).hexdigest()
    if digest != "b0fa8508e9c456f828c08148196d4d5425490095104b4d711e8025a327d61756":
        raise ValueError("Paired cohort changed")
    if len(set(cohort)) != 100 or not set(cohort) <= set(ids):
        raise ValueError("Missing or duplicate question ID in paired cohort")
    return {"paired": cohort}


def partition(ids: list[str], parts: int = 1, tail: int = 0) -> dict[str, list[str]]:
    """Keep the pilot separate. Use stripes or a contiguous tail for a second GPU."""
    if len(ids) != len(set(ids)) or not set(PILOT) <= set(ids):
        raise ValueError("Incomplete pilot or duplicate ID")
    rest = [key for key in ids if key not in PILOT]
    if not 1 <= parts <= len(rest) or not 0 <= tail < len(rest):
        raise ValueError("Invalid allocation")
    if tail and parts != 1:
        raise ValueError("Use either --tail or --parts")
    plan = {"smoke": list(PILOT)}
    if tail:
        plan.update(primary=rest[:-tail], secondary=rest[-tail:])
    else:
        for i in range(parts):
            plan[f"remaining-{i:03d}"] = rest[i::parts]
    flat = [item for group in plan.values() for item in group]
    if Counter(flat) != Counter(ids):
        raise ValueError("Partition lost or duplicated a question")
    return plan


def write_plan(plan: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    metadata = {}
    for name, ids in plan.items():
        path = output / f"{name}.ids"
        path.write_bytes(serialize(ids))
        metadata[name] = dict(n=len(ids), hops=dict(Counter(map(hop, ids))), sha256=sha(path))
    (output / "manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--parts", type=int, default=1)
    group.add_argument("--tail", type=int, default=0)
    group.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    ids = list(load_cohort(args.data))
    plan = paired(ids) if args.paired else partition(ids, args.parts, args.tail)
    print(json.dumps(write_plan(plan, args.output), indent=2))


if __name__ == "__main__":
    main()
