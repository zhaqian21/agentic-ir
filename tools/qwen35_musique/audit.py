"""Check an original SIEVE-BM25 export and produce a table without prompts or answers."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
import string
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cohort import hop, load_cohort, paired

MODELS = {
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
}
FIELDS = (
    "prompt",
    "cached",
    "output",
    "net",
    "calls",
    "search",
    "read",
    "tool_errors",
    "repeated_actions",
)


def expect(ok, label):
    if not ok:
        raise ValueError(label)


def records(path):
    with path.open("rb") as fp:
        for line in fp:
            expect(line.endswith(b"\n"), "Incomplete JSONL record")
            yield json.loads(line)


def read(path):
    return json.loads(path.read_bytes())


def normalize(value):
    raw = value.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", raw).split())


def score(pred, gold):
    a, b = normalize(pred), normalize(gold)
    em = int(bool(b) and a == b)
    x, y = a.split(), b.split()
    overlap = sum((collections.Counter(x) & collections.Counter(y)).values())
    f1 = 2 * overlap / (len(x) + len(y)) if overlap else 0.0
    if a in {"yes", "no", "noanswer"} and a != b:
        f1 = 0.0
    return em, f1


def check_config(c, model):
    expect(c["model"] == model and c["dataset"] == "musique_structured", "Model or dataset")
    expect(c["retriever"] == "agent_research_snip" and c["policy"] == "llm", "Strategy")
    expect(c["prompt_sha256"] == "173e8a4dde7fd63c", "Prompt fingerprint")
    expect(c["token_ruler"] == "tiktoken:o200k_base", "Token counter")
    exp = c["experiment"]
    expect(exp["strategy"] == "research_snip", "Wrong experiment strategy")
    expect(
        exp["retrieval"]["dense_model"] is None and exp["retrieval"]["dense_index"] is None,
        "Dense retrieval is outside this baseline",
    )
    expect(exp["model"]["name"] == model and exp["model"]["backend"] == "api", "Model backend")
    knobs = {
        "agent": dict(max_steps=100, ctx_window=262144, ctx_tokens=230000, ctx_stop_frac=0.9),
        "model": dict(
            driver="loop",
            temperature=0.7,
            top_p=0.95,
            seed=42,
            presence_penalty=1.1,
            max_tokens=4000,
            thinking=False,
        ),
    }
    for section, expected in knobs.items():
        for key, value in expected.items():
            expect(exp[section][key] == value, f"Different {section}.{key}")


def check_server(meta, model):
    expect(meta["model"] == model and meta["revision"] == MODELS[model], "Model revision")
    argv = meta.get("argv", meta.get("args", []))
    for key, value in (
        ("--dtype", "bfloat16"),
        ("--max-model-len", "262144"),
        ("--kv-cache-dtype", "auto"),
    ):
        expect(key in argv and argv[argv.index(key) + 1] == value, key)
    expect("--enable-prefix-caching" in argv, "Prefix cache")
    expect("--enable-prompt-tokens-details" in argv, "Cache token reporting")


def repeats(steps):
    """Count the last action of a repeated span of 1 to 3 tool calls, once per step."""
    history = []
    total = 0
    for item in steps:
        action = item["action"]
        if action == "budget":
            continue
        if action not in ("search_s", "fetch_s"):
            history.append(None)
            continue
        key = [action, item["args"], item["hit_ids"], item["read_ids"], item["observation"]]
        history.append(json.dumps(key, sort_keys=True))
        for width in (1, 2, 3):
            if len(history) < 2 * width:
                continue
            tail = history[-width:]
            if all(tail) and tail == history[-2 * width : -width]:
                total += 1
                break
    return total


def validate_row(r, question):
    qid = r["instance_id"]
    expect(
        question["text"] == r["question"] and question["answer"] == r["gold_answer"],
        "Question or label mismatch",
    )
    supports = question["supports"]
    expect(supports and set(r["gold_ids"]) == supports, "Wrong support documents")
    top10 = {doc["doc_id"] for doc in r["retrieved"][:10]}
    recall = len(top10 & supports) / len(supports)
    expect(math.isclose(recall, r["recall@10"], abs_tol=1e-9), "Wrong recall")
    em, f1 = score(r["final_answer"], question["answer"])
    expect(em == r["answer_em"] and math.isclose(f1, r["answer_f1"], abs_tol=1e-9), "Score")
    expect(0 <= r["cached_input_tokens"] <= r["prompt_tokens"], "Cache usage")
    expect(r["reasoning_tokens"] == 0 and 0 < r["llm_calls"] <= 100, "Unexpected model calls")
    actions = collections.Counter(t["action"] for t in r["trajectory"])
    uncached = r["prompt_tokens"] - r["cached_input_tokens"]
    return dict(
        instance_id=qid,
        hop=hop(qid),
        em=em,
        f1=f1,
        recall10=r["recall@10"],
        answered=int(bool(r["final_answer"].strip())),
        stop=r["stopped"],
        prompt=r["prompt_tokens"],
        cached=r["cached_input_tokens"],
        output=r["completion_tokens"],
        net=uncached + r["completion_tokens"],
        calls=r["llm_calls"],
        search=actions["search_s"],
        read=actions["fetch_s"],
        tool_errors=r["tool_errors"],
        repeated_actions=repeats(r["trajectory"]),
    )


def question_key(text, day):
    return hashlib.sha256(f"Current date: {day}\n\n{text}".encode()).hexdigest()


def check_receipts(rows, receipts, model, seen, cohort=None):
    # The upstream policy prepends the local calendar date to the question.
    # The full cohort contains several identical question texts under distinct IDs.
    # Keep scores per ID, but verify usage jointly for indistinguishable texts.
    expected, observed = (
        collections.defaultdict(collections.Counter),
        collections.defaultdict(collections.Counter),
    )
    if cohort is not None:
        for row in rows:
            text = cohort[row["instance_id"]]["text"]
            expected[text].update(
                {key: row[key] for key in ("prompt", "cached", "output", "calls")}
            )
    keys, dates = {}, set()
    totals = collections.Counter()
    phases = collections.Counter()
    for r in receipts:
        expect(r["id"] not in seen and not r["mock"] and r["model"] == model, "Invalid receipt")
        seen.add(r["id"])
        expect(r["phase"] in {"agent", "prefill", "fallback"}, "Unknown call phase")
        phases[r["phase"]] += 1
        usage = r["usage"]
        prompt, output = usage["prompt_tokens"], usage["completion_tokens"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        expect(0 <= cached <= prompt and output >= 0 and prompt + output <= 262144, "Usage")
        totals.update(prompt=prompt, cached=cached, output=output)
        if cohort is not None:
            if r["question"] not in keys:
                when = datetime.fromtimestamp(r["started"], timezone.utc).date()
                for offset in (-1, 0, 1):
                    day = (when + timedelta(days=offset)).isoformat()
                    if day not in dates:
                        dates.add(day)
                        keys.update({question_key(t, day): t for t in expected})
            expect(r["question"] in keys, "Unknown question in receipt")
            observed[keys[r["question"]]].update(
                prompt=prompt, cached=cached, output=output, calls=int(r["phase"] == "agent")
            )
    expect(expected == observed, "Usage does not match the question")
    for key in ("prompt", "cached", "output"):
        expect(totals[key] == sum(t[key] for t in rows), f"Unreconciled {key} tokens")
    expect(phases["agent"] == sum(t["calls"] for t in rows), "Unreconciled agent requests")
    return phases


def priming(stages):
    times = []
    for stage in stages:
        log = stage / "priming.jsonl"
        if not log.exists():
            times.append(None)
            continue
        traces = list(records(log))
        expect(traces, "Empty warm-up log")
        for event in traces:
            expect(
                event["corpus"] == "musique_structured" and event["strategy"] == "sieve_bm25"
                and event["action"] == "search_s" and 0 < event["n"] <= 2
                and event["seconds"] >= 0 and re.fullmatch("[a-f0-9]{64}", event["sha256"]),
                "Wrong warm-up event",
            )
        first = min(e["started"] for e in records(stage / "receipts.jsonl"))
        expect(traces[0]["timestamp"] <= first, "Model request before warm-up")
        times.append(traces[0]["timestamp"])
    expect(len({t is None for t in times}) == 1, "Mixed warm-up conditions")
    return times[0] is not None


def collect(stages, cohort, expected, model):
    seen = set()
    table = {}
    phases = collections.Counter()
    for stage in stages:
        run = stage / "run"
        check_config(read(run / "config.json"), model)
        servers = sorted(stage.glob("*-server.json"))
        expect(servers, "Missing server configuration")
        for path in servers:
            check_server(read(path), model)
        stats = read(run / "results.json")
        expect(stats["n_errors"] == stats["n_skipped"] == 0, "Unfinished stage")
        rows = []
        for r in records(run / "rows.jsonl"):
            key = r["instance_id"]
            expect(key in expected and key not in table, "Out-of-plan or duplicate question")
            row = validate_row(r, cohort[key])
            table[key] = row
            rows.append(row)
        expect(len(rows) == stats["n"], "Stage count")
        phases.update(check_receipts(rows, records(stage / "receipts.jsonl"), model, seen, cohort))
    expect(len(expected) == len(table) and set(expected) == set(table), "Incomplete cohort")
    return [table[k] for k in expected], phases


def aggregate(rows):
    n = len(rows)
    expect(n, "Empty subset")
    totals = {k: sum(r[k] for r in rows) for k in FIELDS}
    totals.update(
        n=n,
        correct=sum(r["em"] for r in rows),
        answered=sum(r["answered"] for r in rows),
        accuracy=statistics.mean(r["em"] for r in rows),
        f1=statistics.mean(r["f1"] for r in rows),
        recall10=statistics.mean(r["recall10"] for r in rows),
        at_step_limit=sum(r["calls"] == 100 for r in rows),
        with_repeats=sum(r["repeated_actions"] > 0 for r in rows),
        majority_repeats=sum(2 * r["repeated_actions"] > r["calls"] for r in rows),
        stops=dict(collections.Counter(t["stop"] for t in rows)),
    )
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("stages", type=Path, nargs="+")
    args = parser.parse_args()
    truth = load_cohort(args.data)
    order = paired(list(truth))["paired"] if args.paired else list(truth)
    warmed = priming(args.stages)
    rows, phases = collect(args.stages, truth, order, args.model)
    result = {
        "model": args.model,
        "revision": MODELS[args.model],
        "all": aggregate(rows),
        "phases": dict(phases),
        "ids_sha256": hashlib.sha256(("\n".join(order) + "\n").encode()).hexdigest(),
    }
    result["by_hop"] = {str(h): aggregate([r for r in rows if r["hop"] == h]) for h in (2, 3, 4)}
    if warmed:
        result["retrieval_startup"] = "prewarmed"
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(json.dumps(result["all"], indent=2))


if __name__ == "__main__":
    main()
