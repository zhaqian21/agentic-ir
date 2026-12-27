"""No model, API key, dataset or external index needed."""
import json
from dataclasses import replace
from unittest import TestCase

from .blind import Reply
from .context import Passage, bytes_used
from .stream import Chain, RankMemo, Turn, finish


class Engine:
    def __init__(self):
        self.calls = 0

    def run_with_count(self, expr, k):
        self.calls += 1
        if expr == "error":
            raise ValueError("bad query")
        return ([(str(expr), k, self.calls)], 1)

    def soft_topk(self, values, k):
        return self.run_with_count(values, k)[0]


class Ranking(TestCase):
    def test_preserves_results_not_mutations(self):
        engine = Engine()
        memo = RankMemo(engine)
        old = memo.run_with_count(("AND", "a", "b"))
        old[0].clear()
        new = memo.run_with_count(("AND", "a", "b"))
        self.assertEqual((len(new[0]), engine.calls), (1, 1))
        new[0].clear()
        self.assertEqual(len(memo.run_with_count(("AND", "a", "b"))[0]), 1)
        memo.run_with_count(("AND", "a", "b"), 5)
        memo.run_with_count(("NOT", "a", "b"))
        memo.soft_topk(["AND", "a", "b"], 5)
        memo.soft_topk(["AND", "b", "a"], 5)
        memo.soft_topk(["AND", "a", "b"], 5)
        self.assertEqual((memo.counts["exact"], memo.counts["exact_hits"]), (3, 2))
        self.assertEqual((memo.counts["soft"], memo.counts["soft_hits"]), (2, 1))
        RankMemo(engine).run_with_count(("AND", "a", "b"))
        self.assertEqual(engine.calls, 6)

    def test_exceptions_eviction_and_unhashable_input(self):
        m = RankMemo(Engine(), 1)
        for _ in range(2):
            with self.assertRaises(ValueError):
                m.run_with_count("error")
        for expr in (["term"], ["term"], "a", "b", "a"):
            m.run_with_count(expr)
        self.assertEqual(m.counts["exact"], 7)
        self.assertEqual(m.counts["exact_hits"], 0)
        dense = Engine()
        dense.dense = True
        with self.assertRaises(ValueError):
            RankMemo(dense)


Q = "Who made the spool?"
DOC = Passage("private", "snippet", "Alina made the spool.")
T = Turn("search_s", 200, 160, 8, 10, "maker", (DOC,))


class Prefix(TestCase):
    def test_net_spend_and_single_finish(self):
        stream = Chain(Q, 2048, share=.25)
        self.assertIsNone(stream.advance(T))
        stop = stream.advance(replace(T, prompt=700, cached=100))
        self.assertEqual((stop.calls, stop.spent, stop.reason), (2, 656, "spending"))
        self.assertNotIn("private", str(stop.messages))
        self.assertLessEqual(bytes_used(stop.cards), 6400)
        replied = []
        def solve(messages, cap):
            self.assertEqual(cap, 512)
            self.assertEqual(tuple(messages), stop.messages)
            replied.append(messages)
            return Reply(json.dumps(dict(status="answer", id=1, quote=DOC.text, answer="Alina")))
        self.assertEqual(finish(stop, solve), "Alina")
        self.assertEqual(len(replied), 1)
        self.assertEqual(finish(stop, lambda *_: Reply('{"status":"open"}')), "")
        self.assertEqual(finish(stop, lambda *_: Reply(json.dumps(dict(status="answer", id=1,
            quote="Colin made it.", answer="Colin")))), "")
        with self.assertRaises(RuntimeError):
            stream.advance(replace(T, raw="future answer"))

    def test_pressure_separate_from_uncached_spending(self):
        stream = Chain(Q, 2048)
        stop = stream.advance(replace(T, prompt=1400, cached=1400, observation_tokens=96))
        self.assertEqual(stop.projected_context, 1536)
        self.assertEqual((stop.spent, stop.reason), (8, "pressure"))
        no_evidence = Chain(Q, 2048).advance(Turn("none", 1560, 1560, 8))
        self.assertEqual(finish(no_evidence, self.fail), "")

    def test_clipped_field_never_silently_becomes_the_answer(self):
        stream = Chain(Q)
        t = replace(T, action="none", raw="<answer>12", clipped=True)
        for ignored in [replace(t, clipped=False), replace(t, finish="length"),
                        replace(t, action="search_s"), replace(t, raw="<answer>12</answer>"),
                        replace(t, raw="<answer>21")]:
            self.assertIsNone(stream.advance(ignored))
        self.assertIsNone(stream.advance(t))
        stop = stream.advance(t)
        self.assertEqual((stop.calls, stop.reason), (7, "repeated_field"))
        self.assertNotIn("<answer>12", str(stop.messages))

    def test_progress_and_new_entities_reset_plateau(self):
        stream = Chain(Q)
        for _ in range(9):
            self.assertIsNone(stream.advance(T))
        self.assertIsNone(stream.advance(replace(T, query="maker sapphire")))
        self.assertIsNone(stream.advance(T))
        self.assertIsNone(stream.advance(T))
        self.assertIsNone(stream.advance(replace(T, spans=(replace(DOC, text="Alina lived in Pavia."),))))
        self.assertIsNone(stream.advance(T))
        self.assertIsNone(stream.advance(T))
        stop = stream.advance(T)
        self.assertEqual((stop.calls, stop.reason), (16, "plateau"))

    def test_final_overrides_soft_limits_and_bad_receipts(self):
        for action in ("answer", "error", "refusal"):
            stream = Chain(Q, 2048)
            self.assertIsNone(stream.advance(replace(T, prompt=2000, action=action)))
            self.assertTrue(stream.closed)
        for bad in (replace(T, cached=210), replace(T, completion=-1), replace(T, action="budget")):
            with self.assertRaises(ValueError):
                Chain(Q).advance(bad)

    def test_switches(self):
        stream = Chain(Q, 2048, plateau=False, repetition=False, pressure=False, spending=False)
        for _ in range(20):
            self.assertIsNone(stream.advance(replace(T, action="none", raw="<answer>4", clipped=True,
                                                     prompt=1800)))
        self.assertFalse(stream.closed)
