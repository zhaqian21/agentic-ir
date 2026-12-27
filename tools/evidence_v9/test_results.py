"""Checks for a paired comparison where two review policies can each run tools."""
from statistics import mean
import unittest
from . import results as stats


class Accounting(unittest.TestCase):
    def setUp(self):
        self.rows = stats.load()
        self.report = stats.analyze(self.rows)
        self.total = self.report["planned"]

    def test_sample(self):
        self.assertEqual(self.report["no_overlap"]["n"], 10)
        self.assertEqual([self.report["hops"][k]["n"] for k in "234"], [10, 10, 10])
        self.assertEqual(sum(r["shared"] for r in self.rows), 43)

    def test_no_multiple_counting(self):
        a, b, c = self.total["arms"].values()
        for k in ("calls", "net", "input", "cached", "output"):
            self.assertEqual(self.total["physical"][k], b["path"][k]+c["path"][k]-a["path"][k])
        for k in ("search", "read", "rank"):
            self.assertEqual(self.total["counts"]["physical_"+k], b[k]+c[k]-a[k])

    def test_rates_and_contrasts(self):
        for a in "abc":
            self.assertEqual(mean(row[a+"_em"] for row in self.rows), self.total["arms"][a]["em"])
        for b, a in ("ba", "ca", "cb"):
            dif = self.total["pairs"][b+"-"+a]
            self.assertEqual(dif["wins"]-dif["losses"],
                             self.total["arms"][b]["correct"]-self.total["arms"][a]["correct"])
            self.assertEqual(dif["wins"]+dif["losses"]+dif["tied"], len(self.rows))
        self.assertEqual(stats.exact_p(0, 0), 1)
        self.assertEqual(stats.exact_p(5, 0), .0625)
        self.assertEqual(stats.exact_p(1, 6), stats.exact_p(6, 1))

    def test_invalid_usage_and_missing_retention(self):
        row = self.rows[0]
        for field, v in (("a_cached", row["a_input"]+1), ("a_calls", 101), ("b_gap", 2),
                         ("c_calls", 3), ("c_kept_cards", row["c_start_cards"]+1),
                         ("c_lost_visible", 1), ("c_read", 2), ("b_f1", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                stats.validate({**row, field: v})

    def test_evidence_accounting(self):
        for row in self.rows:
            self.assertEqual(row["c_start_cards"], row["c_kept_cards"])
            for a in ("b", "c"):
                if row[a+"_all_support"] > row["a_all_support"]:
                    self.assertEqual(row[a+"_new_support"], 1)
                if row[a+"_new_support"]:
                    self.assertEqual(row[a+"_search"], 1)
        self.assertEqual(self.total["counts"]["c_lost_visible"], 0)

    def test_cannot_substitute_a_valid_draft(self):
        self.assertEqual(stats.combine(self.rows, []), self.rows)
        with self.assertRaises(ValueError):
            stats.combine(self.rows, [next(r for r in self.rows if r["a_ok"])])

    def test_order_independence(self):
        self.assertEqual(self.total, stats.summary(list(reversed(self.rows))))

    def test_separate_retry_charge(self):
        extra = stats.load(stats.EXTRA, True)
        missing = [r for r in self.rows if not r["a_ok"]]
        self.assertTrue(missing)
        self.assertEqual({r["num"] for r in extra}, {r["num"] for r in missing})
        paired = stats.combine(self.rows, extra)
        self.assertTrue(all(r["a_ok"] and r["b_ok"] and r["c_ok"] for r in paired))
        actual = stats.panels()["physical_all"]
        for k in ("calls", "net", "input", "cached", "output"):
            self.assertEqual(actual[k], stats.usage(paired, stats.ARMS)[k] +
                             stats.usage(missing, stats.ARMS)[k])
        for changed in (extra*2, [{**extra[0], "a_ok": 0}], [{**extra[0], "shared": -1}]):
            with self.assertRaises(ValueError):
                stats.combine(self.rows, changed)

    def test_why_usage_differs(self):
        for rows in (self.rows, stats.combine(self.rows, stats.load(stats.EXTRA, True))):
            breakdown = stats.breakdown(rows)
            groups = list(breakdown["by_first_decision"].values())
            for field in ("n", "v8_minus_v9_net", "b_search", "c_search", "b_new_support", "c_new_support"):
                self.assertEqual(sum(g[field] for g in groups), breakdown["all_rows"][field])
            self.assertEqual(breakdown["all_rows"]["v8_minus_v9_net"],
                             stats.usage(rows, "ab")["net"] - stats.usage(rows, "ac")["net"])
            matched = breakdown["both_second"]
            self.assertEqual(matched["c_kept_cards"], matched["c_start_cards"])
            self.assertEqual(matched["c_start_cards"], matched["b_start_cards"])
        physical = stats.diagnostics()["actual_tools"]
        extra = stats.load(stats.EXTRA, True)
        for k in ("search", "read", "rank"):
            self.assertEqual(physical[k], self.total["counts"]["physical_"+k] +
                             stats.summary(extra)["counts"]["physical_"+k])


if __name__ == "__main__":
    unittest.main()
