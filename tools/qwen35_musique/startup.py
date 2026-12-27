"""Compare identical first searches with and without priming the local Lucene reader."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from threading import Barrier

from audit import expect, records

DS = "musique_structured"


def sample(folder, width):
    # Select by the time the first response arrived, independent of its answer quality.
    tag = folder / "reused-rows.json"
    copied = set(json.loads(tag.read_bytes())["rows"]) if tag.exists() else set()
    timestamps = {}
    for row in records(folder / "receipts.jsonl"):
        if row["phase"] == "agent":
            timestamps.setdefault(row["question"], row["started"] + row["elapsed"])
    from audit import question_key
    from datetime import datetime, timedelta, timezone

    days = set()
    for stamp in timestamps.values():
        day = datetime.fromtimestamp(stamp, timezone.utc).date()
        days.update((day + timedelta(days=d)).isoformat() for d in (-1, 0, 1))
    queue = {}
    for row in records(folder / "run" / "rows.jsonl"):
        key = row["instance_id"]
        if key in copied:
            continue
        expect(key not in queue, "Duplicate ID")
        keys = {question_key(row["question"], d) for d in days} & timestamps.keys()
        expect(len(keys) == 1, "Ambiguous first response")
        item = row["trajectory"][0]
        if item["action"] == "search_s":
            queue[key] = (timestamps[keys.pop()], row["question"], item)
    expect(2 <= width <= min(64, len(queue)), "Insufficient first searches")
    order = sorted(queue, key=lambda q: (queue[q][0], q))[:width]
    return {key: queue[key] for key in order}


def run(queue, index, warm):
    import pyserini.pyclass  # Load the JVM before starting worker threads.
    from agent_search.corpus.fingerprint import corpus_fingerprint
    from agent_search.evaluation.corpus_units import _build_document_corpus
    from agent_search.evaluation.datasets import load_dataset_by_name
    from agent_search.retrievers.engines import Engines
    from agent_search.retrievers.lucene.index_builder import is_built
    from agent_search.strategies.sieve import sieve_bm25
    from agent_search.tools.base import EpisodeState

    expect(os.environ.get("BQL_DENSE", "0") == "0", "Requires BM25")
    index = str(index.resolve())
    instances = load_dataset_by_name(DS)
    units = _build_document_corpus(instances[0].docs)
    expect(
        len(units) == 16583 and is_built(index, DS, len(units), corpus_fingerprint(units)),
        "Expected a complete existing Lucene index",
    )
    byid = {unit.doc_id: unit for unit in units}
    engines = Engines(units, DS, index_root=index, rebuild=False).build(["bql"])

    def run_one(question, args, gate=None):
        state = EpisodeState(question=question)
        box = sieve_bm25.toolbox(state, units, byid, engines, corpus_key=DS)
        if gate:
            gate.wait(timeout=90)
        out = box.run("search_s", args)
        expect(not out.startswith("ERROR"), "Tool returned an error")
        return list(state.last_hits), hashlib.sha256(out.encode("utf8")).hexdigest()

    def query(qid, gate=None):
        _, question, step = queue[qid]
        return run_one(question, step["args"].copy(), gate)

    def batch():
        gate = Barrier(len(queue))
        with ThreadPoolExecutor(max_workers=len(queue)) as pool:
            return dict(zip(queue, pool.map(lambda q: query(q, gate), queue)))

    def mismatch(group):
        return {
            "hits": [k for k in queue if group[k][0] != baseline[k][0]],
            "observation": [k for k in queue if group[k][1] != baseline[k][1]],
        }

    if warm:
        run_one("index warmup", {"query": "music", "k": 2})
    first = batch()
    baseline = {q: query(q) for q in queue}
    second = {q: query(q) for q in queue}
    later = [batch() for _ in range(3)]
    recorded = {
        key: (v[2]["hit_ids"], hashlib.sha256(v[2]["observation"].encode("utf8")).hexdigest())
        for key, v in queue.items()
    }
    return {
        "n": len(queue),
        "warm_up_first": warm,
        "query_ids": list(queue),
        "first_batch_s": max(v[0] for v in queue.values()) - min(v[0] for v in queue.values()),
        "serial_sha256": hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest(),
        "recorded_vs_serial": mismatch(recorded),
        "first_vs_serial": mismatch(first),
        "second_serial": mismatch(second),
        "repeated_parallel": [mismatch(m) for m in later],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warm-up", action="store_true")
    parser.add_argument("stage", type=Path)
    opts = parser.parse_args()
    expect(not opts.output.exists(), "Use a new output file")
    queue = sample(opts.stage, opts.width)
    result = run(queue, opts.index, opts.warm_up)
    with opts.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    print(
        "Warm-up",
        result["warm_up_first"],
        "queries",
        result["n"],
        "first vs serial",
        len(result["first_vs_serial"]["hits"]),
        "recorded vs serial",
        len(result["recorded_vs_serial"]["hits"]),
        "subsequent vs serial",
        [len(x["hits"]) for x in result["repeated_parallel"]],
    )


if __name__ == "__main__":
    main()
