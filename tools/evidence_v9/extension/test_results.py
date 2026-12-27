"""Independent invariants for accounting and sample membership."""
import unittest
from collections import Counter
from .. import results as base
from . import results as report
from . import validation


class ExtensionAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = base.load()
        cls.rows = report.load()
        cls.items = cls.old + cls.rows
        cls.extra = report.load(report.EXTRA, supplement=True) if report.EXTRA.exists() else []
        cls.data = report.panels()

    def test_strata(self):
        self.assertEqual(sorted(r["num"] for r in self.items), list(range(1, 101)))
        self.assertEqual(Counter(r["hop"] for r in self.items), {2: 34, 3: 33, 4: 33})
        self.assertEqual(Counter(r["hop"] for r in self.items if not r.get("held_overlap")),
                         {2: 34, 3: 33, 4: 16})
        self.assertEqual(self.data["strict_new"]["planned"]["n"], 53)

    def test_preserve_primary(self):
        self.assertEqual(self.data["pilot"]["planned"], base.panels()["primary"]["planned"])
        main = self.data["primary"]["planned"]
        for k in ("net", "calls", "input", "cached", "output", "miss"):
            self.assertEqual(main["physical"][k], sum(self.data[p]["planned"]["physical"][k]
                                                     for p in ("extension", "pilot")))
        for n in ("search", "rank", "read"):
            self.assertEqual(main["counts"]["physical_"+n],
                             sum(v[n] for k, v in main["arms"].items() if k != "a") - main["arms"]["a"][n])

    def test_strict_and_exposed_are_disjoint_and_exhaustive(self):
        whole = self.data["primary"]["planned"]
        parts = [self.data[p]["planned"] for p in ("strict", "previously_exposed")]
        self.assertEqual(whole["n"], sum(p["n"] for p in parts))
        for a in base.ARMS:
            self.assertEqual(whole["arms"][a]["correct"], sum(p["arms"][a]["correct"] for p in parts))
            self.assertAlmostEqual(whole["arms"][a]["f1"]*whole["n"],
                                   sum(p["arms"][a]["f1"]*p["n"] for p in parts))
            for k in ("calls", "input", "cached", "output", "net"):
                self.assertEqual(whole["arms"][a]["path"][k],
                                 sum(p["arms"][a]["path"][k] for p in parts))

    def test_supplement_never_replaces_nonempty_draft(self):
        for source, extra in [(self.old, base.load(base.EXTRA, True)), (self.rows, self.extra)]:
            eligible = {r["num"] for r in source if not r["a_ok"]}
            self.assertTrue({r["num"] for r in extra} <= eligible)
            paired = base.combine(source, extra)
            for r, s in zip(source, paired, strict=True):
                if r["a_ok"]:
                    self.assertEqual(r, s)
        self.assertEqual(self.data["sensitivity"]["planned"]["n"], 100)

    def test_all_charges_including_failed_attempts(self):
        ledger = self.data["confirmed"]
        for k in ledger["all"]:
            self.assertEqual(ledger["all"][k], ledger["extension"][k]+ledger["pilot"][k])
        first = self.data["primary"]["planned"]["physical"]
        for k in ("net", "input", "cached", "output", "calls"):
            total = first[k]+base.usage(base.load(base.EXTRA, True), base.ARMS)[k]
            for row in self.extra:
                total += base.usage([row], "bc" if row["recovered_field"] else base.ARMS)[k]
            self.assertEqual(ledger["all"][k], total)

    def test_invalid_overlap(self):
        two = next(r for r in self.rows if r["hop"] == 2)
        for values in (dict(num=30), dict(num=101), dict(held_overlap=1), dict(pilot_overlap=-1),
                       dict(pilot_overlap=3), dict(shared=1, held_overlap=1, pilot_overlap=1)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                report.validate({**two, **values})

    def test_validation_table(self):
        records = validation.load()
        all_counts = validation.report()["primary"]
        self.assertEqual(sum(all_counts[k] for k in validation.PROPOSALS), all_counts["submitted"])
        self.assertEqual(sum(all_counts[k] for k in validation.INVALID),
                         self.data["primary"]["planned"]["counts"]["c_invalid"])
        self.assertLessEqual(all_counts["only_same_value_quote"], all_counts["all_sources_exact"])
        self.assertLessEqual(all_counts["all_sources_exact"], all_counts["premise_citation"])
        for field, value in (("bad_json", -1), ("model_gap", 2), ("num", 0)):
            with self.assertRaises(ValueError):
                validation.validate({**records[0], field: value}, self.items[0])

    def test_draft_cost_tail_uses_draft_only(self):
        main = self.data["primary"]
        amounts = sorted((base.net(r, "a") for r in self.items), reverse=True)
        for key, record in main["draft_cost_concentration"].items():
            self.assertEqual(record["net"], sum(amounts[:int(key)]))

    def test_all_retained_cards_and_cost_differences(self):
        for p in ("primary", "extension", "strict", "sensitivity"):
            items = self.data[p]["planned"]
            diag = self.data[p]["decision_groups"]
            groups = list(diag["by_first_decision"].values())
            self.assertEqual(items["n"], sum(v["n"] for v in groups))
            self.assertEqual(items["arms"]["b"]["path"]["net"] - items["arms"]["c"]["path"]["net"],
                             sum(v["v8_minus_v9_net"] for v in groups))
            self.assertEqual(items["counts"]["c_kept_cards"], items["counts"]["c_start_cards"])
            self.assertEqual(diag["both_second"]["c_kept_cards"], diag["both_second"]["b_start_cards"])


if __name__ == "__main__":
    unittest.main()
