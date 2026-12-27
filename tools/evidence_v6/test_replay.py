"""Exercise the same API as the primary replay, on newly authored toy tools."""
from __future__ import annotations

from copy import deepcopy
import unittest

from agent_search.agent.loop import Step
from agent_search.tokens import count_tokens
from tools.evidence_v3.sieve import tool
from tools.evidence_v4.compact import wrap
from tools.evidence_v5.measure import visible
from tools.evidence_v5.replay import Case, replay as previous
from tools.evidence_v5.sieve import one_document
from tools.evidence_v5.test_v5 import listing, frame, source
from .gain import Ledger
from .intent import Intent
from .replay import replay
from .reuse import compile_doc
from .test_intent import near
from .view import Options, View


def response(q, doc="a", snippet="A port."):
    return listing(q=q, doc=doc, snippet=snippet).replace("expression", compile_doc(q))


def search(q, doc="a", snippet="A port."):
    args = {"query": q}
    return dict(action="search_s", args=args, hit_ids=[doc],
                observation=response(q, doc, snippet), raw_output=tool("search_s", args),
                prompt_tokens=50, completion_tokens=5)


def done(answer):
    return dict(action="answer", args={}, hit_ids=[], observation="(episode ended)",
                raw_output=f"<answer>{answer}</answer>", prompt_tokens=50, completion_tokens=5)


def reject(_):
    raise AssertionError("Unexpected side read")


def case(steps):
    return Case("What was the cost of the observatory?", steps, {})


def fragments(tape, i):
    return {(f.doc, f.kind, f.text) for f in visible(tape, i)}


class ReplayTests(unittest.TestCase):
    def test_prompt_prefix_blindness(self):
        base = [search("Mica ferry timetable"), search("Mica ferry schedule")]
        a, b = [replay(case(base + [done(answer)]), encoder=near, reader=reject)
                for answer in ("North", "South")]
        self.assertEqual(a.hashes, b.hashes)
        self.assertEqual(a.gains, b.gains)
        self.assertEqual(a.gains[-1].intent.kind, "semantic")
        self.assertEqual(a.audit["view"]["coach"], 1)
        self.assertEqual(a.dispatches.count("search_s"), 2)
        self.assertEqual(a.verdict.state, "missing")

    def test_visible_evidence_conservation(self):
        steps = [search("Mica"), search("Mica"), search("Mica Bay", snippet="It cost 12."),
                 search("Mica Bay", snippet="It cost 12."), done("12")]
        x = case(steps)
        before = deepcopy(x)
        v4 = previous(x, "v4", reader=reject)
        v6 = replay(x, encoder=near, reader=reject, options=Options(probe=False))
        self.assertEqual(v6.dispatches.count("search_s"), 2)
        self.assertEqual(v6.audit["view"]["coach"], 1)
        self.assertEqual(v6.audit["view"]["table"], 2)
        self.assertEqual(v6.gains[2].revised, ("a",))
        self.assertTrue(v6.gains[2].links)
        for i in range(len(steps)):
            self.assertEqual(fragments(v4, i), fragments(v6, i))
        self.assertEqual(x, before)
        self.assertEqual(v6.trajectory.final_answer, "12")

    def test_single_probe_and_advisory_verdict(self):
        args = [search("Copper Harbor"), search("Copper Harbor"), search("Copper Harbor")]
        reads = []
        body = one_document({"a": source()})

        def counted(d):
            reads.append(d)
            return body(d)

        t = replay(case(args + [done("East Hill")]), encoder=None, reader=counted)
        self.assertEqual(reads, ["a"])
        self.assertEqual(t.audit["view"]["excerpt"], 1)
        self.assertEqual(t.audit["memo"]["search_hit"], 2)
        self.assertFalse(t.verdict.review)
        self.assertEqual(t.verdict.witness.kind, "extra")
        self.assertEqual(t.trajectory.final_answer, "East Hill")

    def test_partial_has_no_verdict(self):
        x = Case("What was its height?", [search("Mica")], {}, partial=True)
        t = replay(x, encoder=near, reader=reject)
        self.assertIsNone(t.verdict)
        self.assertGreater(t.tail, 0)
        self.assertEqual(len(t.prompts), 1)
        self.assertFalse(fragments(t, 0))

    def test_retries_and_changed_window(self):
        q = "Copper Harbor"
        raw = tool("search_s", {"query": q})
        steps = [Step("search_s", {"query": q}, response(q), raw_output=raw) for _ in range(2)]
        ledger = Ledger("Who built the observatory?")
        gains = {i: ledger.record(i, Intent("exact", 1), q, s.observation, ["a"])
                 for i, s in enumerate(steps, 1)}
        v = View("Who built the observatory?", lambda _: "ERROR: no section", count_tokens, 32,
                 Options())
        messages = frame(steps)
        a = v.messages(messages, steps, gains, 10000)
        self.assertEqual(a, v.messages(messages, steps, gains, 10000))
        self.assertEqual(v.stats()["probe"], 1)
        shifted = messages[:2] + messages[4:]
        self.assertEqual(v.messages(shifted, steps, gains, 10000), shifted)
        damaged = deepcopy(messages)
        damaged[3]["content"] = wrap("ERROR: partial")
        self.assertEqual(v.messages(damaged, steps, gains, 10000), damaged)

    def test_replay_detects_changed_raw_response(self):
        x = case([search("Mica"), search("Mica", doc="b"), done("10")])
        with self.assertRaisesRegex(ValueError, "observation|recording|proposal"):
            replay(x, reader=reject, encoder=None)


if __name__ == "__main__":
    unittest.main()
