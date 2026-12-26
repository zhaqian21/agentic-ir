import csv
import unittest

from compare import (IDS, ROOT, FULL_IDS, ORIGINAL, SUPPLEMENT, assemble, load_sample,
                     paired_pvalue, read_metrics, summarize)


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


class ExpansionTest(unittest.TestCase):
    def setUp(self):
        self.base = read_metrics(ORIGINAL)
        self.extra = read_metrics(SUPPLEMENT)
        self.ids = FULL_IDS.read_text(encoding="utf-8-sig").splitlines()

    def test_original_manifest_and_unchanged_pilot(self):
        raw, ids = load_sample("original")
        pilot, first = load_sample("pilot")
        self.assertEqual((len(ids), len(raw), len(self.extra)), (100, 300, 6))
        self.assertEqual(ids[:15], first)
        self.assertEqual(raw[:45], pilot)
        rejected = {(int(r["num"]), r["arm"]) for r in self.base if r["stopped"] == "provider_rejected"}
        self.assertEqual(rejected, {(68, "bm25"), (68, "bge"), (89, "fused")})

    def test_matched_and_original_totals(self):
        cases = {
            "paired": ([21, 20, 21], [1124320, 1461719, 1237702], 100),
            "original": ([21, 19, 21], [1114191, 1420809, 1273275], 100),
            "common": ([21, 19, 21], [1051923, 1405414, 1196646], 98),
        }
        for name, (correct, net, n) in cases.items():
            with self.subTest(name=name):
                metrics, ids = load_sample(name)
                report = summarize(metrics, ids)
                arms = list(report["arms"].values())
                self.assertEqual([m["correct"] for m in arms], correct)
                self.assertEqual([m["net"] for m in arms], net)
                self.assertEqual(len(metrics), 3 * n)
                self.assertEqual(len(ids), n)
                self.assertTrue(all(m["net"] == m["raw"] - m["cached"] for m in arms))
                expected = {"2": 34, "3": n - 67, "4": 33}
                for groups in report["by_hop"].values():
                    self.assertEqual({k: v["n"] for k, v in groups.items()}, expected)

    def test_replacements_are_whole_triples(self):
        samples = assemble(self.base[::-1], self.extra[::-1], self.ids)
        raw, ids = samples["paired"]
        self.assertEqual([i for i, pair in enumerate(zip(self.ids, ids), 1) if pair[0] != pair[1]], [68, 89])
        self.assertEqual(len(set(ids) & set(self.ids)), 98)
        pairs = summarize(raw, ids)["paired_correct"]["bm25-fused"]
        self.assertEqual([len(pairs[k]) for k in ("bm25", "fused", "both", "neither")], [6, 6, 15, 73])
        self.assertEqual(pairs["exact_p"], 1.0)

    def test_reject_bad_supplement(self):
        def change(key, value):
            return [{**row, key: value} if row["num"] == "68" else row for row in self.extra]

        wrong_hop = [{**row, "hops": "2", "instance": "musique_structured__2hop__123_321"}
                     if row["num"] == "68" else row for row in self.extra]
        for extra in (self.extra[1:], [], change("num", "67"), change("instance", self.ids[67]),
                      change("stopped", "provider_rejected"), wrong_hop):
            with self.assertRaises(ValueError):
                assemble(self.base, extra, self.ids)

    def test_reject_hidden_failures(self):
        for field, val in [("em", "1"), ("f1", "0.1"), ("stopped", "unknown")]:
            edited = [{**row, field: val} if row["stopped"] == "provider_rejected" else row
                      for row in self.base]
            with self.assertRaises(ValueError):
                assemble(edited, self.extra, self.ids)

    def test_exact_pairs(self):
        self.assertEqual(paired_pvalue(0, 0), 1.0)
        self.assertEqual(paired_pvalue(6, 0), 0.03125)
        self.assertEqual(paired_pvalue(7, 2), paired_pvalue(2, 7))


if __name__ == "__main__":
    unittest.main()
