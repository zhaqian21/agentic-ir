"""Checks for paired accounting and the frozen numeric export."""
from copy import deepcopy
from math import isclose
import unittest

from . import results as stats


class Accounting(unittest.TestCase):
    def setUp(self):
        self.rows = stats.load()
        self.report = stats.analyze(self.rows)
        self.t = self.report["planned"]

    def test_sample_counts(self):
        self.assertEqual(self.report["complete"]["n"], 30)
        self.assertEqual(self.report["no_overlap"]["n"], 19)
        for h in ("2", "3", "4"):
            self.assertEqual(self.report["hops"][h]["n"], 10)
        self.assertEqual(sum(r["shared"] for r in self.rows), 30)

    def test_shared_usage_once(self):
        a, b, c = self.t["arms"].values()
        for key in ("net", "input", "cached", "output", "calls"):
            self.assertEqual(self.t["physical"][key], b["path"][key] + c["path"][key] - a["path"][key])
        self.assertEqual(self.t["physical"]["calls"], 395)
        self.assertEqual(self.t["physical"]["net"], 519089)
        self.assertEqual([s["path"]["net"] for s in (a, b, c)], [248409, 437136, 330362])

    def test_supplemental_tool_accounting(self):
        t = self.t["counts"]
        self.assertEqual((t["search"], t["read"], t["rank"]), (206, 71, 253))
        self.assertEqual((t["total_search"], t["total_read"], t["total_rank"]), (233, 96, 294))
        self.assertEqual(t["add_search"], t["first_gap"])
        self.assertEqual(t["support_gains"], 1)
        self.assertEqual(t["all_support"], 11)
        self.assertLessEqual(t["new_support"], t["hit_support"])

    def test_paired_contrasts(self):
        self.assertTrue(all(self.t["arms"][a]["correct"] == 7 for a in stats.ARMS))
        for diff in ("b-a", "c-b", "c-a"):
            self.assertEqual(self.t["pairs"][diff]["tied"], 30)
        self.assertEqual(stats.exact_p(0, 0), 1)
        self.assertTrue(isclose(stats.exact_p(0, 5), .0625))
        self.assertTrue(isclose(stats.exact_p(2, 7), stats.exact_p(7, 2)))
        # A text change that preserves the same EM outcome is not a win.
        self.assertEqual(self.t["counts"]["c_changed"], 1)

    def test_invalid_rows(self):
        row = next(r for r in self.rows if r["first_agree"])
        for field, value in (("c_calls", 3), ("add_read", 1), ("add_search", 1),
                             ("b_f1", -1), ("c_cached", row["c_input"]+1),
                             ("first_gap", 1), ("a_f1", float("nan")),
                             ("c_em", 1-row["a_em"]), ("second_call", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                stats.validate({**row, field: value})

    def test_reject_replacement_of_a_valid_draft(self):
        self.assertEqual(stats.combine(self.rows, []), self.rows)
        with self.assertRaises(ValueError):
            stats.combine(self.rows, [deepcopy(self.rows[0])])

    def test_collected_outcomes_independent_of_order(self):
        self.assertEqual(self.t, stats.summary(list(reversed(self.rows))))


if __name__ == "__main__":
    unittest.main()
