"""Measure V4 on a fixed SIEVE trace. No calls to the model or the index."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import re

from .compact import Window, wrap


_REF = re.compile(r"  \[same card as tool result (\d+), rank (\d+)\]\Z")
_ROW = re.compile(r"(?m)^  ([1-9][0-9]*)([ ~]) ")
_READ = re.compile(r"  \[same passage as tool result (\d+)\]\Z")


def _rows(text):
    starts = [m.start() for m in _ROW.finditer(text)]
    return [text[a:b-1] for a, b in zip(starts, starts[1:] + [len(text)+1])]


def expand(observation, previous):
    """Decode using only this message and already displayed messages, never a raw trace."""
    def source(number):
        if not 0 < number <= len(previous):
            raise ValueError("Reference outside visible prefix")
        return previous[number-1]

    if observation.startswith("fetch:"):
        ref = _READ.search(observation)
        if ref:
            original = source(int(ref[1]))
            if not original.startswith(observation[:ref.start()] + "  ") or _READ.search(original):
                raise ValueError("Invalid passage reference")
            return original
    if not observation.startswith("search:"):
        return observation
    output = [observation.partition("\n")[0]]
    for row in _rows(observation):
        ref = _REF.search(row)
        if not ref:
            output.append(row)
            continue
        source_table = source(int(ref[1]))
        old_rows = _rows(source_table)
        rank = int(ref[2])
        if not source_table.startswith("search:") or not 0 < rank <= len(old_rows):
            raise ValueError("Invalid card reference")
        old = old_rows[rank-1]
        if _REF.search(old) or not old.startswith(f"  {rank}"):
            raise ValueError("Expected the full earlier card")
        restored = re.sub(r"^  [0-9]+", _ROW.match(row)[0].rstrip(" ~"), old, count=1)
        if not restored.startswith(row[:ref.start()] + "  §["):
            raise ValueError("Reference changes document, title or fallback status")
        output.append(restored)
    return "\n".join(output) if len(output) > 1 else observation


def audit_messages(before, after, count):
    """Check all references and classify new vs previously submitted input bytes."""
    if len(before) != len(after) or before[:2] != after[:2] or len(before) % 2:
        raise ValueError("Unexpected prompt structure")
    stats = Counter()
    visible = []
    for idx, (left, right) in enumerate(zip(before, after)):
        a, b = left["content"], right["content"]
        stats["input"] += count(a)
        stats["packed"] += count(b)
        if idx < 2 or idx % 2 == 0:
            if left != right:
                raise ValueError("Modified a non-observation")
            continue
        for text in (a, b):
            if not (text.startswith("<tool_response>\n") and text.endswith("\n</tool_response>")):
                raise ValueError("Unknown response wrapper")
        body = b[len("<tool_response>\n"):-len("\n</tool_response>")]
        if a != b:
            if count(a) <= count(b) or wrap(expand(body, visible)) != a:
                raise ValueError("Prompt replacement not recoverable or not shorter")
            stats["checked"] += 1
        visible.append(body)
    return stats


def replay(policy, task, steps, count, *, tag="s"):
    """Replay immutable recorded outputs even beyond a fork, solely for input accounting."""
    from agent_search.agent.loop import Step

    view = Window(count, tag)
    measure = lru_cache(maxsize=512)(count)
    history = []
    totals = Counter()
    first = 0
    for step in steps:
        action = step["action"]
        if action != "budget":
            before = policy.build_messages(task, history)
            after = view.messages(before, history)
            turn = audit_messages(before, after, measure)
            totals.update(turn)
            totals["calls"] += 1
            if before != after:
                totals["changed_calls"] += 1
                if not first:
                    first = totals["calls"]
            if history and history[-1].name in ("search_"+tag, "fetch_"+tag):
                if len(before) < 4:
                    raise ValueError("Newest tool result fell outside the prompt")
                left, right = before[-1]["content"], after[-1]["content"]
                totals["new"] += measure(left)
                totals["new_packed"] += measure(right)
                if left != right:
                    totals["changed_results"] += 1
                    totals["cards"] += right.count("[same card as tool result ")
                    totals["reads"] += right.count("[same passage as tool result ")
        # Only after measuring the current request can its recorded response be used.
        logged = Step(action, step.get("args", {}), step.get("observation", ""),
                      raw_output=step.get("raw_output", ""))
        logged.hit_ids = step.get("hit_ids")
        history.append(logged)
    return {k: totals[k] for k in ("calls", "changed_calls", "checked", "input", "packed",
                                  "new", "new_packed", "changed_results", "cards", "reads")} | {
        "first": first
    }
