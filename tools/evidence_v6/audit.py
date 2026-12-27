"""Fixed-action experiment. Private inputs stay outside the repository."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from agent_search.evaluation.metrics import recall_at_k
from agent_search.tokens import count_tokens
from tools.evidence_v5.measure import score, visible
from tools.evidence_v5.replay import replay as previous
from .replay import replay
from .verify import check, evidence
from .view import Options


PRIMARY = ("v4", "v5", "v6")
ABLATIONS = dict(no_bge=Options(), no_probe=Options(probe=False),
                 no_pack=Options(pack=False), no_coach=Options(coach=False),
                 no_memo=Options(memo=False))
KINDS = ("fresh", "exact", "alias", "semantic", "protected")
STATES = ("linked", "mention", "conflict", "missing")


def incremental(tape):
    prior, size, shifts = [], 0, 0
    count = lru_cache(maxsize=512)(count_tokens)
    for p in tape.prompts:
        offset = 0
        for a, b in zip(prior, p):
            if a != b:
                break
            offset += 1
        shifts += int(offset < len(prior))
        size += sum(count(m["content"]) for m in p[offset:])
        prior = p
    return size, shifts


def changed(x, y):
    edits = [i for i, (a, b) in enumerate(zip(x.hashes, y.hashes, strict=True), 1) if a != b]
    return len(edits), next(iter(edits), 0)


def validate(source, other):
    if source.repairs != other.repairs or source.choices != other.choices:
        raise ValueError("Changed pre-controller actions")
    if source.usage != other.usage or source.prompts[0] != other.prompts[0]:
        raise ValueError("Changed template, budget or track length")
    for a, b in zip(source.steps, other.steps, strict=True):
        if any(getattr(a, f) != getattr(b, f) for f in
               ("name", "args", "raw_output", "observation", "hit_ids", "read_ids")):
            raise ValueError("Raw steps diverged")
    if source.trajectory and source.trajectory.final_answer != other.trajectory.final_answer:
        raise ValueError("Recorded candidate changed")


def fragment_set(tape, i):
    return {(f.doc, f.kind, f.text) for f in visible(tape, i)}


def run(case, reader, encoder, *, ablations=True):
    """No labels supplied here. V3 reconstructs the historical prompt hashes."""
    traces = {a: previous(case, a, reader=reader) for a in ("v3", "v4", "v5")}
    traces["v6"] = replay(case, reader=reader, encoder=encoder)
    if ablations:
        for name, options in ABLATIONS.items():
            traces[name] = replay(case, reader=reader, encoder=None if name == "no_bge" else encoder,
                                  options=options)
    reference = traces["v4"]
    for a, t in traces.items():
        validate(traces["v3"], t)
        if a in {"v3", "v4", "v5"}:
            continue
        if a == "no_memo" and t.hashes != traces["v6"].hashes:
            raise ValueError("Memoization changed the prompt")
        for i in range(len(t.prompts)):
            if not fragment_set(reference, i) <= fragment_set(t, i):
                raise ValueError(f"Lost V4 evidence in {a} at request {i+1}")
    return traces


def evaluate(traces, case, answer, support):
    """Gold is consulted after the episode and never passed to a policy or verifier."""
    source, base = traces["v3"], traces["v4"]
    n = len(source.prompts)
    actions = Counter(s.name for s in source.steps)
    rank = list(dict.fromkeys(d for s in source.steps for d in [*s.hit_ids, *s.read_ids]))
    recall = recall_at_k(rank, support, 10)
    rows, views, flags = [], {}, {}
    for a, t in traces.items():
        if a == "v3":
            continue
        if not case.partial:
            items = evidence(t.steps[:-1], t.prompts[-1])
            v = check(case.question, t.trajectory.final_answer, items)
            if hasattr(t, "verdict") and v != t.verdict:
                raise ValueError("Verifier saw a different prompt")
            flags[a] = v
        guard, memo = t.audit["guard"], t.audit.get("memo", {})
        reused = memo.get("search_hit", 0)
        failures = guard.get("skipped_failure", 0)
        listings = guard.get("skipped_listing", 0)
        searches = t.dispatches.count("search_s")
        reads = t.dispatches.count("fetch_s")
        if searches + reused + failures + listings != actions["search_s"]:
            raise ValueError("Search dispatch mismatch")
        if reads + memo.get("fetch_hit", 0) != actions["fetch_s"]:
            raise ValueError("Read dispatch mismatch")
        actual = [e for e in t.edits if e.step < n]
        events = Counter(e.kind for e in actual)
        if tuple(t.hashes) not in views:
            views[tuple(t.hashes)] = score(t, answer, support)
        quality = views[tuple(t.hashes)]
        if events["excerpt"] != int(any(f.kind == "extra" for f in visible(t, n-1))):
            raise ValueError("Unexpected excerpt count")
        inc, shifts = incremental(t)
        edits, first = changed(base, t)
        diffs, first_source = changed(source, t)
        rows.append(dict(
            arm=a, calls=n, partial=int(case.partial), searches=actions["search_s"],
            fetches=actions["fetch_s"], dispatched=searches, direct=reads,
            memo_search=reused, memo_fetch=memo.get("fetch_hit", 0),
            restored=memo.get("restored", 0), surface_changed=memo.get("surface_changed", 0),
            reject_skip=failures, listing_skip=listings,
            probes=events["probe"], shown=events["excerpt"], coach=events["coach"],
            echo=events["echo"], table=events["table"], focus=events["focus"],
            scanned=sum(e.scanned for e in actual),
            scanned_tail=sum(e.scanned for e in t.edits if e.step == n),
            probe_gold=sum(e.doc in support for e in actual if e.kind == "probe"),
            shown_gold=sum(e.doc in support for e in actual if e.kind == "excerpt"),
            input=sum(t.lengths), increment=inc, shifts=shifts, tail=t.tail,
            source_changes=diffs, source_first=first_source, changed=edits, first=first,
            gold=len(support), top10_gold=round(recall * len(support)), **quality))
    return rows, flags


def predict_audit(trace, support):
    """Post-hoc row for every search including invalid listings and pending tails."""
    output = []
    by_pos = {g.step: g for g in trace.gains}
    seen = set()
    for i, step in enumerate(trace.steps, 1):
        if step.name == "search_s":
            g = by_pos.get(i)
            fresh = (set(g.fresh) - seen) if g else set()
            kind = g.intent.kind if g else "unparsed"
            output.append(dict(
                step=i, kind=kind, dense=int(bool(g and g.intent.dense_hit)),
                repeat=int(bool(g and g.intent.repeated)), valid=int(bool(g and g.valid)),
                zero=int(bool(g and g.zero_text)), stalled=int(bool(g and g.stalled)),
                new_docs=len(g.fresh) if g else 0, new_support=len(fresh & support),
                changed_windows=len(g.revised) if g else 0, links=g.links if g else 0,
                pending=int(i == len(trace.steps))))
        seen.update(step.hit_ids)
        seen.update(step.read_ids)
    return output
