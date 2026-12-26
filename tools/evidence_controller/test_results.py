"""Offline accounting checks for paired episodes with common prefixes."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report.results import evidence_results, read_audit, read_evidence, read_metrics, summarize, validate


class ReportTests(unittest.TestCase):
    def test_development_total(self):
        rows = read_metrics("dev6")
        report = summarize(rows[::-1], "dev6")
        self.assertEqual(report["actual_net"], 105427)
        self.assertEqual(report["arms"]["bm25"]["correct"], 2)
        self.assertEqual(report["arms"]["policy"]["correct"], 2)
        self.assertEqual(report["changed_by_outcome"], {"win": [], "loss": [], "tie": [3, 6]})
        self.assertEqual(report["arms"]["policy"]["net"], 69108)
        self.assertEqual(report["arms"]["bm25"]["net"], 84896)

    def test_missing_or_duplicate(self):
        rows = read_metrics("dev6")
        for sample in [rows[1:], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                validate(sample, "dev6")

    def test_invalid_shared_prefix_or_scores(self):
        rows = read_metrics("dev6")
        for key, value in [("net", "0"), ("calls", "0"), ("f1", "nan"), ("hops", "4"),
                           ("shared_net", "0"), ("change_at", "1"), ("actual_net", "2")]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                validate([rows[0], {**rows[1], key: value}, *rows[2:]], "dev6")

    def test_cohorts_and_splits(self):
        sample = read_metrics("backtest100")
        report = summarize(sample, "backtest100")
        dev = read_metrics("dev6")
        self.assertFalse({r["instance"] for r in sample} & {r["instance"] for r in dev})
        self.assertEqual(report["arms"]["bm25"]["correct"], 21)
        self.assertEqual(report["arms"]["bm25"]["net"], 1124320)
        self.assertEqual(report["changed"]["policy"]["n"], 47)
        self.assertEqual(report["arms"]["bm25"]["actual_net"], 0)
        self.assertEqual({h: r["n"] for h, r in report["by_hop"]["policy"].items()},
                         {"2": 34, "3": 33, "4": 33})
        new = report["arms"]["policy"]
        shared = sum(int(r["shared_net"]) for r in sample if r["arm"] == "policy")
        self.assertEqual(report["actual_net"], new["net"] - shared)
        self.assertEqual(report["actual_net"], 738982)
        self.assertEqual(new["net"], 1110297)
        self.assertEqual(new["correct"], 21)
        self.assertEqual(report["changed_by_outcome"]["win"], [48, 74])
        self.assertEqual(report["changed_by_outcome"]["loss"], [15, 37])
        self.assertEqual(report["exact_p"], 1.0)
        self.assertEqual(report["reads"], dict(n=47, nonempty=41, supporting_doc=16,
                                               nonempty_support=14, first_open_support=9))

    def test_evidence_and_displaced_searches(self):
        data = read_metrics("backtest100")
        pairs = validate(data, "backtest100")
        records = read_evidence()
        evidence = evidence_results(data, pairs, records[::-1])
        self.assertEqual(evidence, dict(bm25_grounded_em=19, policy_grounded_em=15,
                                        grounded_win=[74], grounded_loss=[3, 15, 18, 37, 46],
                                        grounded_p=0.21875, searches_with_new_docs=31,
                                        searches_with_new_support=8, never_recovered_positions=[6, 21]))
        for key, value in [("num", "2"), ("policy_grounded_em", "1"), ("never_recovered", "100")]:
            with self.assertRaises(ValueError):
                evidence_results(data, pairs, [{**records[0], key: value}, *records[1:]])
        with self.assertRaises(ValueError):
            evidence_results(data, pairs, records[1:])

    def test_read_trace_must_match_fork(self):
        data, reads = read_metrics("dev6"), read_audit("dev6")
        for audit in [reads[:-1], reads + reads[:1], [{**reads[0], "rank": "0"}, reads[1]],
                      [{**reads[0], "change_at": "4"}, reads[1]],
                      [{**reads[0], "supporting_doc": "2"}, reads[1]]]:
            with self.assertRaises(ValueError):
                summarize(data, "dev6", audit=audit)


if __name__ == "__main__":
    unittest.main()
