import unittest
from dataclasses import dataclass
from io import StringIO

from . import chain
from .report import DATA, FRESH, HISTORY, analyze, load, paired_p, validate


@dataclass
class Table:
    text: str

    def open(self, **kwargs):
        return StringIO(self.text)


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.report = analyze(cls.data)

    def test_pairing(self):
        self.assertEqual(sum(map(len, self.data.values())), 445)
        block = self.report["paired"]
        self.assertEqual((block["all_wrong"], block["all_correct"]), (18, 3))
        for name, scores, n in (("paired", [10, 7, 7, 9, 7], 29),
                                ("no_overlap", [9, 6, 6, 8, 6], 22)):
            x = self.report[name]["arms"]
            self.assertEqual([x[a]["correct"] for a in FRESH], scores)
            self.assertEqual({x[a]["n"] for a in FRESH}, {n})
        self.assertEqual([self.report["history"]["arms"][a]["correct"] for a in HISTORY],
                         [21, 20, 21])

    def test_discordances(self):
        self.assertEqual(paired_p(0, 0), 1)
        self.assertEqual(paired_p(1, 3), paired_p(3, 1))
        block = self.report["paired"]["pairs"]
        x = block["v6-stock"]
        self.assertEqual((x["wins"], x["losses"], x["p"]), (0, 3, 0.25))
        self.assertEqual(x["loss_profile"]["from_support"], 3)
        self.assertEqual(x["loss_profile"]["flagged"], 0)
        self.assertEqual((x["visible"]["new"], x["visible"]["already_correct"]), (4, 4))
        self.assertEqual((block["v6-fix"]["wins"], block["v6-fix"]["losses"]), (3, 3))
        self.assertEqual(block["v5-fix"]["p"], 0.625)

    def test_visibility(self):
        x = self.report["paired"]["arms"]["v6"]
        self.assertEqual(x["stages"], [7, 7, 5, 5, 5])
        self.assertEqual((x["display_lost"], x["display_added"], x["trimmed"]), (0, 0, 0))
        self.assertEqual(x["candidate"]["in_passage"], [6, 17])
        self.assertEqual(x["visible_miss_counts"]["non_title"], 7)
        self.assertEqual((x["all_support"], x["all_support_correct"]), (16, 5))
        self.assertEqual((x["sent"], x["read_ops"], x["rankings"]), (263, 69, 320))

    def test_reads_and_packets(self):
        x = self.report["paired"]["arms"]["v6"]
        self.assertEqual((x["first_read"], x["first_adds"]), (29, 0))
        self.assertEqual((x["bridge_read"], x["bridge_adds"]), (14, 1))
        self.assertEqual(self.report["paired"]["unique_bridge_adds"], 1)
        self.assertEqual(self.report["history"]["unique_bridge_adds"], 6)
        self.assertEqual((x["mixed"]["both"], x["mixed"]["separate_both"]), (5, 2))
        self.assertEqual((x["topic"]["correct_retained"], x["mixed"]["correct_retained"]), (3, 7))

    def test_reject_corrupt_measures(self):
        record = next(iter(self.data["v6"].values()))
        for field, value in (("em", 3), ("recall10", float("nan")), ("topic_tokens", 513),
                             ("mixed_tokens", -1), ("arm", "other"), ("stage", 7)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(dict(record, **{field: value}))

    def test_require_exact_panel_and_schema(self):
        lines = DATA.read_text(encoding="utf8").splitlines()
        for example in (lines[:-1], lines + [lines[-1]], [lines[0]+",note", *lines[1:]]):
            with self.assertRaises(ValueError):
                load(Table("\n".join(example)))
        self.assertEqual(self.report, analyze(load(Table("\n".join([lines[0], *reversed(lines[1:])])))))

    def test_auxiliary_labels(self):
        joined = chain.join(self.data)
        summary = chain.analyze(joined)
        fresh = summary["paired"]
        self.assertEqual(fresh["all_wrong_never_visible"], 12)
        regressions = [r for i, r in joined["v6"].items() if not r["em"] and joined["stock"][i]["em"]]
        self.assertEqual(len(regressions), 3)
        self.assertTrue(all(r["intermediates"] and r["from_support"] for r in regressions))
        self.assertFalse(any(r["repair"] or r["redirect"] or r["flagged"] for r in regressions))
        self.assertEqual([fresh[a]["strict_or_alternative"] for a in FRESH], [13, 9, 9, 11, 9])
        self.assertEqual(fresh["v6"]["missing_final_stages"], [4, 3, 4])
        self.assertEqual([summary["history"][a]["wrong_missing_final"] for a in HISTORY], [34, 38, 36])
        for section in summary.values():
            for r in section.values():
                if isinstance(r, dict):
                    self.assertEqual(r["wrong"], r["wrong_missing_intermediate"] +
                                     r["wrong_missing_final"] + r["wrong_all_visible"])
                    self.assertEqual(r["wrong_missing_final"], sum(r["missing_final_stages"]))

    def test_auxiliary_panel_rejects_unaligned_rows(self):
        text = chain.CHAIN.read_text(encoding="utf8").splitlines()
        for lines in (text[:-1], text + text[-1:]):
            with self.assertRaises(ValueError):
                chain.join(self.data, Table("\n".join(lines)))
