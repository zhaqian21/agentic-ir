"""Synthetic cases only. Run with the pinned SIEVE and dependency checkouts."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest

from agent_search.agent.loop import Step, Task, run_episode
from agent_search.agent.policies import AgentPolicy
from agent_search.tokens import count_tokens
from tools.evidence_v4.compact import wrap
from .passages import focus, split, unpack
from .repeat import Guard
from .sieve import episode, one_document
from .view import Options, View


QUESTION = "Where did Copper Harbor build its observatory?"
QUERY = '"Copper Harbor"[title]'
LONG = " OR ".join(f'"Mountain {i}"[title]' for i in range(20))


def listing(doc="a", title="Copper Harbor", q=QUERY, snippet="A port.", *, flag=" "):
    return (f"search: {q}  ->  expression   (1 matches, top 1):\n"
            f"  1{flag} {doc}  {title!r}  §[Sea·Past,…]  ib[Type]  matched: title  » {snippet}")


def search(q=QUERY, text=None, doc="a"):
    return Step("search_s", {"query": q}, text or listing(doc=doc, q=q), raw_output=q)


def frame(steps):
    messages = [dict(role="system", content="s"), dict(role="user", content=QUESTION)]
    for step in steps:
        messages += [dict(role="assistant", content=step.raw_output),
                     dict(role="user", content=wrap(step.observation))]
    return messages


def source(doc="a"):
    headings = [(f"Chapter {i}", "Water flowed into the bay. " * 12) for i in range(12)]
    headings.append(("Science", "The observatory was finally built on East Hill."))
    return SimpleNamespace(doc_id=doc, metadata={}, sections=headings)


def reject(*_):
    raise AssertionError("unexpected side read")


class TestPassages(unittest.TestCase):
    def test_coverage(self):
        read = unpack(one_document({"a": source()})("a"))
        text = focus(read, QUESTION, QUERY, "Copper Harbor", count_tokens, 32)
        self.assertLessEqual(count_tokens(text), 512)
        self.assertTrue(text.startswith(read.header))
        self.assertIn("Chapter 0", text)
        self.assertIn("## Science\nThe observatory was finally built on East Hill.", text)
        self.assertNotIn("Chapter 7", text)
        self.assertIn("[…]", text)

    def test_segments(self):
        body = "Old.  More.\n\n## Next\nEarned 2.5 points. Details."
        spans = list(split(body, count_tokens, 64))
        self.assertEqual([(s.heading, s.text) for s in spans],
                         [("", "Old.  More."), ("## Next", "Earned 2.5 points. Details.")])

    def test_no_last_constraint_loss(self):
        text = "Copper Harbor. " + "Water. " * 900
        item = unpack("fetch:\n  [x §History]  " + text)
        self.assertIsNone(focus(item, QUESTION, QUERY, "Copper Harbor", count_tokens, 32))
        text += "The observatory stood on a hill. " + ("wonder " * 800) + "mineral."
        item = unpack("fetch:\n  [x §History]  " + text)
        self.assertIsNone(focus(item, QUESTION + " Which mineral?", QUERY,
                                "Copper Harbor", count_tokens, 32))

    def test_leave_intact(self):
        for bad in ["fetch:\n  [a §one]  X\n  [b §two]  Y",
                    "fetch:\n  [a §A]  ERROR: missing", "fetch:\n  [d §A]  <tool_call>",
                    "fetch:\n  [a §A]  [same passage as tool result 1]"]:
            self.assertIsNone(unpack(bad))
        for label, text in [("one", "Tiny."), ("infobox", "number=7; " * 800),
                            ("body", "plain. " * 900 + "(truncated)"),
                            ("body", "wood. " * 1200)]:
            read = unpack(f"fetch:\n  [d §{label}]  {text}")
            self.assertIsNone(focus(read, QUESTION, QUERY, "Copper Harbor", count_tokens, 32))


class TestView(unittest.TestCase):
    def test_one_probe_hidden_heading_and_retries(self):
        calls = []
        def reader(doc):
            calls.append(doc)
            return one_document({doc: source(doc)})(doc)
        view = View(QUESTION, reader, count_tokens, 32)
        steps = [search(), search(doc="b")]
        orig = frame(steps)
        snapshot = copy.deepcopy(orig)
        out = view.messages(orig, steps, ctx_tokens=4096)
        self.assertIn("## Science", out[3]["content"])
        self.assertIn("East Hill", out[3]["content"])
        self.assertNotIn("additional excerpt", out[5]["content"])
        self.assertEqual(orig, snapshot)
        self.assertEqual(out, view.messages(orig, steps, ctx_tokens=4096))
        self.assertEqual(orig, view.messages(orig, steps, ctx_tokens=1))
        self.assertEqual(calls, ["a"])
        self.assertEqual(view.stats()["excerpt"], 1)
        self.assertLessEqual(view.events[-1].delta, 130)

    def test_grounding(self):
        for txt in [listing(title="River Port"), listing(flag="~"),
                    listing().replace("(1 matches", "(0 exact matches"),
                    listing(snippet="The observatory location and build cost."),
                    listing().replace("  1  ", "  2  "), listing(doc="a<evil>"),
                    listing().replace("  §", " "), "ERROR: missing"]:
            step = search(text=txt)
            view = View(QUESTION, reject, count_tokens, 32)
            orig = frame([step])
            self.assertEqual(orig, view.messages(orig, [step], ctx_tokens=4096))

    def test_document_identity_and_quota(self):
        steps = [search(), search(doc="other")]
        for observation in ("fetch:\n  [b §body]  The observatory.", "fetch:\n  [a §body]  No match."):
            view = View(QUESTION, lambda doc: observation, count_tokens, 32)
            self.assertEqual(frame(steps), view.messages(frame(steps), steps, ctx_tokens=4096))
            self.assertEqual(view.stats()["probe"], 1)

    def test_permutation(self):
        outcomes = []
        for doc in ("neutral", "id_209", "z.foo"):
            view = View(QUESTION, one_document({doc: source(doc)}), count_tokens, 32)
            hist = [search(doc=doc)]
            text = view.messages(frame(hist), hist, ctx_tokens=4096)[3]["content"]
            outcomes.append(text.replace(doc, "id"))
        self.assertEqual(len(set(outcomes)), 1)

    def test_row_choice_precedes_read(self):
        rows = listing(title="River Port") + "\n" + listing(doc="b").split("\n")[1].replace(
            "  1  ", "  2  ")
        steps = [search(text=rows)]
        view = View(QUESTION, one_document({"b": source("b")}), count_tokens, 32)
        out = view.messages(frame(steps), steps, ctx_tokens=4096)
        self.assertEqual(view.events[0].doc, "b")
        self.assertIn("[b §body]", out[3]["content"])

    def test_no_read_after_explicit_open(self):
        steps = [search(q="sea", text=listing(q="sea")),
                 Step("fetch_s", {"rank": 1, "section": "Past"},
                      "fetch:\n  [a §Past]  Sailors.", raw_output="read"), search()]
        view = View(QUESTION, reject, count_tokens, 32)
        self.assertEqual(frame(steps), view.messages(frame(steps), steps, ctx_tokens=4096))

    def test_window_drift(self):
        view = View(QUESTION, reject, count_tokens, 32)
        steps = [search()]
        orig = frame(steps)
        self.assertEqual(orig[:2], view.messages(orig[:2], steps, ctx_tokens=4096))
        orig[2]["content"] += " extra"
        self.assertEqual(orig, view.messages(orig, steps, ctx_tokens=4096))

    def test_repeat_only_within_window(self):
        failure = f"search: {LONG}  ->  expr\nBQL parse error: query {LONG}"
        steps = [search(LONG, failure), search("fresh", "empty query"), search(LONG, failure)]
        view = View(QUESTION, reject, count_tokens, 32)
        orig = frame(steps)
        out = view.messages(orig, steps, ctx_tokens=4096)
        self.assertEqual(out[2], orig[2])
        self.assertIn("BQL parse error", out[3]["content"])
        self.assertIn("same search as tool call 1", out[6]["content"])
        self.assertEqual(view.messages(orig[:2] + orig[-2:], steps, ctx_tokens=4096),
                         orig[:2] + orig[-2:])
        self.assertEqual(steps[2].observation, failure)


class Stub:
    tools = ("search_s", "fetch_s")

    def __init__(self, kind):
        self.last_hits, self.calls, self.kind = [], 0, kind

    def run(self, name, args):
        q = args["query"]
        self.calls += 1
        if self.kind == "listing":
            self.last_hits = ["a"]
            return listing(q=q)
        if self.kind == "transient":
            return "ERROR: backend unavailable"
        return f"search: {q}  ->  expr\nBQL {self.kind} error: failed"


class TestGuard(unittest.TestCase):
    def test_reuse(self):
        for mode in ("parse", "type", "listing"):
            box = Stub(mode)
            guard = Guard(box, count_tokens, 32)
            a = guard.run("search_s", {"query": LONG})
            self.assertEqual(a, guard.run("search_s", {"query": LONG}))
            self.assertEqual(box.calls, 1)
            box.last_hits = ["new"]
            self.assertEqual(a, guard.run("search_s", {"query": LONG}))
            self.assertEqual(box.calls, 2 if mode == "listing" else 1)
            self.assertEqual(box.last_hits, ["a"] if mode == "listing" else ["new"])

    def test_fresh_constraints_and_scope(self):
        box = Stub("listing")
        guard = Guard(box, count_tokens, 32)
        for q, k in [(LONG, 5), (LONG, 6), (LONG.replace("9", "8"), 5),
                     (LONG + " NOT ice", 5), (LONG.replace("title", "body"), 5),
                     (LONG + " OR Moon", 5), ("short", 5), ("short", 5)]:
            guard.run("search_s", {"query": q, "k": k})
        self.assertEqual(box.calls, 8)
        Guard(box, count_tokens, 32).run("search_s", {"query": LONG})
        self.assertEqual(box.calls, 9)

    def test_no_reuse_on_backend_error(self):
        guard = Guard(Stub("transient"), count_tokens, 32)
        for _ in range(2):
            guard.run("search_s", {"query": LONG})
        self.assertEqual(guard.calls, 2)

    def test_loop_and_cleanup(self):
        instructions = iter(['<tool_call>{"name":"search_s","query":"Copper Harbor"}</tool_call>',
                             "<answer>East Hill</answer>"])
        prompts, changes = [], []
        def gen(messages):
            prompts.append(messages)
            return next(instructions)
        base, box = AgentPolicy(gen, "test"), Stub("listing")
        with episode(base, box, QUESTION, tape_reader=one_document({"a": source()}),
                     repaired=changes.append) as active:
            out = run_episode(active.policy, Task("q", QUESTION), active.workspace, [],
                              max_steps=100, terminal="answer", domain="general")
            self.assertEqual(out.final_answer, "East Hill")
            self.assertEqual(out.llm_calls, 2)
            self.assertEqual(len(changes), 1)
            self.assertIn("East Hill", prompts[1][-1]["content"])
            self.assertNotIn("East Hill", out.steps[0].observation)
        self.assertFalse({"build_messages", "propose"} & vars(base).keys())


if __name__ == "__main__":
    unittest.main()
