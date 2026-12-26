import csv
import unittest

from compare import IDS, ROOT, read_metrics, summarize


class PairedPilotTest(unittest.TestCase):
    def setUp(self):
        self.rows = read_metrics()
        self.ids = IDS.read_text(encoding="utf-8-sig").splitlines()

    def test_coverage_and_totals(self):
        result = summarize(self.rows, self.ids)
        self.assertEqual((len(self.ids), len(self.rows)), (15, 45))
        for arm, net, right in [("bm25", 116730, 5), ("bge", 282090, 5), ("fused", 228247, 3)]:
            metrics = result["arms"][arm]
            self.assertEqual(metrics["net"], net)
            self.assertEqual(metrics["net"], metrics["raw"] - metrics["cached"])
            self.assertEqual(metrics["correct"], right)
            hops = result["by_hop"][arm]
            self.assertEqual({k: v["n"] for k, v in hops.items()}, {"2": 5, "3": 5, "4": 5})

    def test_matches_stored_bm25_results(self):
        with (ROOT / "results/musique-longcat-bm25.csv").open(encoding="utf-8-sig", newline="") as f:
            baseline = {row["instance"]: row for row in csv.DictReader(f)}
        self.assertEqual(set(self.ids), set(baseline))
        for row in self.rows:
            if row["arm"] != "bm25":
                continue
            saved = baseline[row["instance"]]
            for new, old in (("em", "answer_em"), ("f1", "answer_f1"), ("recall10", "recall_at_10"),
                             ("calls", "calls"), ("search", "n_search"), ("fetch", "n_fetch"),
                             ("empty", "empty_queries")):
                self.assertEqual(float(row[new]), float(saved[old]))

    def test_paired_by_id_not_row_order(self):
        result = summarize(self.rows[::-1], self.ids)
        self.assertEqual(result, summarize(self.rows, self.ids))
        self.assertEqual(result["paired_correct"]["bm25-fused"]["bm25"], [7, 10])
        self.assertEqual(result["paired_correct"]["bm25-bge"]["both"], [2, 3, 7, 10, 15])

    def test_incomplete_or_duplicate(self):
        for rows in [self.rows[:-1], self.rows + [self.rows[0]]]:
            with self.assertRaises(ValueError):
                summarize(rows, self.ids)

    def test_reject_inconsistent_rows(self):
        for key, value in [("cached", "10000000"), ("calls", "-1"), ("em", "2"),
                           ("f1", "nan"), ("recall10", "1.1"), ("arm", "unknown"),
                           ("hops", "4"), ("instance", "invalid"), ("extra_column", "text")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([{**self.rows[0], key: value}, *self.rows[1:]], self.ids)

    def test_does_not_count_cache_as_net(self):
        changed = [{**self.rows[0], "cached": "0"}, *self.rows[1:]]
        after = summarize(changed, self.ids)["arms"]["bm25"]
        before = summarize(self.rows, self.ids)["arms"]["bm25"]
        self.assertEqual(after["raw"], before["raw"])
        self.assertEqual(after["net"] - before["net"], int(self.rows[0]["cached"]))


if __name__ == "__main__":
    unittest.main()
