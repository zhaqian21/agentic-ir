from copy import deepcopy
import unittest

from tools.evidence_v4.summarize import prompt_summary, timed_summary


class Measurements(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(rep=rep, i=i, first=(i+rep) % 2, different=0, search=6, fetch=2,
                          base_search_ns=1000000, opt_search_ns=500000, exact_misses=5,
                          exact_hits=1, soft_hits=0, soft_misses=1, skipped=5, errors=0,
                          rank_free=1, prepared=4, reused=1, historic_text=0,
                          historic_ranks=0, historic_top=0)
                     for rep in [1, 2] for i in range(1, 101)]

    def test_pair_counts_are_per_run(self):
        report = timed_summary(self.rows)
        self.assertEqual(report["search"], 600)
        self.assertEqual(report["rank_requests"], 700)
        self.assertEqual(report["rank_executed"], 600)
        self.assertEqual(report["speedup"], 2.0)
        self.assertEqual(report["faster_questions"], 100)

    def test_reject_unpaired_or_non_equivalent_measurements(self):
        for field in ["first", "different", "reused", "i"]:
            rows = deepcopy(self.rows)
            rows[0][field] += 1
            with self.assertRaises(ValueError):
                timed_summary(rows)

    def test_token_denominators_and_sensitivity(self):
        data = [dict(input=100, packed=60, new=60, new_packed=50, calls=5, first=2,
                     changed_calls=4, checked=6, cards=2, reads=0),
                dict(input=100, packed=100, new=30, new_packed=30, calls=2, first=0,
                     changed_calls=0, checked=0, cards=0, reads=0)]
        report = prompt_summary(data)
        self.assertEqual(report["percent"], 20)
        self.assertEqual(report["new_percent"], 11.11)
        self.assertEqual(report["leave_one_out"], [0, 40])
        data[0]["packed"] = 110
        with self.assertRaises(ValueError):
            prompt_summary(data)
