"""Regression tests for the frozen eight redirects and accounting boundaries."""
import unittest

from tools.evidence_v3.continued import complete
from tools.evidence_v3.summarize import load, summarize


class Continuations(unittest.TestCase):
    def setUp(self):
        self.rows = load("continuations")
        self.audit = load("diagnostics")

    def test_observed_answers(self):
        s = complete(self.rows, self.audit)
        self.assertEqual(s["original"]["em"], 21)
        self.assertEqual((s["full"]["em"], s["full"]["n"]), (23, 100))
        self.assertEqual((s["wins"], s["losses"], s["ties"]), ([17, 74], [], 98))
        self.assertEqual(s["original"]["recall10"], s["full"]["recall10"])
        self.assertEqual(s["same_support_sets"], 8)
        self.assertEqual(summarize()["answers"]["full"]["covered"], 92)

    def test_shared_tokens_never_billed_twice(self):
        s = complete(self.rows, self.audit)
        self.assertEqual((s["prefix"]["calls"], s["prefix"]["net"]), (169, 165546))
        self.assertEqual((s["new"]["calls"], s["new"]["net"]), (135, 374121))
        self.assertEqual(s["new"]["uncached"] + s["new"]["output"], s["new"]["net"])
        self.assertEqual(s["net_delta"], s["new"]["net"] - s["original_tail"]["net"])
        self.assertEqual(s["first_net_delta"], 109011)
        self.assertEqual(s["full"]["net"], 1281401)

    def test_missing_duplicate_extra(self):
        for invalid in (self.rows[:-1], self.rows + self.rows[:1], self.rows + [dict(self.rows[0], num=1)]):
            with self.assertRaises(ValueError):
                complete(invalid, self.audit)

    def test_wrong_prefix_or_unfinished_answer(self):
        for key in ("prefix_calls", "prefix_prompt", "fork", "original_tail_output", "answered"):
            wrong = dict(self.rows[0])
            wrong[key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                complete([wrong, *self.rows[1:]], self.audit)

    def test_impossible_cost_or_overlong_trace(self):
        for invalid in (dict(new_cached=self.rows[0]["new_prompt"] + 1), dict(new_output=-1),
                        dict(new_calls=99, steps=104), dict(em=2), dict(grounded_em=1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                complete([dict(self.rows[0], **invalid), *self.rows[1:]], self.audit)

    def test_invalid_first_request_cycle_and_support(self):
        for invalid in (dict(v3_first_cached=999999), dict(v3_first_prompt=999999),
                        dict(v3_cycle_start=1, v3_cycle_length=4), dict(v3_supports=0)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                complete(self.rows, [dict(self.audit[0], **invalid), *self.audit[1:]])


if __name__ == "__main__":
    unittest.main()
