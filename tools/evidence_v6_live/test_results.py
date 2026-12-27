"""Check denominators, usage, retrieval costs and paired tests without any API calls."""
import unittest

from .report import ARMS, exact, load, report, validate


class Results(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load()
        cls.stats = report(cls.rows)

    def triples(self, key, cohort="all"):
        return tuple(self.stats[cohort][a][key] for a in ARMS)

    def test_pairing(self):
        self.assertEqual(self.stats, report(self.rows[::-1]))
        for broken in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                validate(broken)
        for k in ("overlap", "hop", "net", "cached", "tools", "em", "dispatched", "reads", "calls"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate([dict(self.rows[0], **{k: self.rows[0][k] + 2}), *self.rows[1:]])

    def test_full_and_strata(self):
        self.assertEqual(self.triples("n"), (30, 30, 30))
        self.assertEqual(self.triples("em"), (7, 9, 8))
        for h, counts in zip((2, 3, 4), ((2, 3, 2), (3, 3, 3), (2, 3, 3))):
            self.assertEqual(self.triples("em", f"hop{h}"), counts)
        self.assertEqual(self.triples("n", "no_overlap"), (23, 23, 23))
        self.assertEqual(self.triples("em", "no_overlap"), (6, 8, 7))
        self.assertEqual(self.triples("net", "no_overlap"), (187324, 104744, 157437))
        self.assertEqual({t["hop"] for t in self.rows if t["overlap"]}, {4})
        self.assertEqual(sum(t["overlap"] for t in self.rows if t["arm"] == "v6"), 18)

    def test_ledger(self):
        self.assertEqual(self.triples("net"), (283109, 216598, 230639))
        self.assertEqual(self.triples("net_median"), (6018, 2421, 4298))
        self.assertEqual(self.triples("calls"), (388, 359, 388))
        self.assertEqual(self.triples("retries"), (6, 2, 5))
        for key, total in (("cached", 9287883), ("miss", 671890), ("output", 58456), ("net", 730346)):
            self.assertEqual(sum(self.triples(key)), total)

    def test_retrieval(self):
        self.assertEqual(self.triples("searches"), (282, 270, 286))
        self.assertEqual(self.triples("dispatched"), (282, 270, 270))
        self.assertEqual(self.triples("reads"), (75, 73, 71))
        self.assertEqual(self.triples("probes"), (0, 18, 3))
        self.assertEqual(self.triples("tools"), (357, 343, 341))
        self.assertEqual(self.triples("rank"), (341, 331, 329))
        self.assertEqual(self.triples("search_errors"), (0, 3, 0))
        self.assertEqual(self.triples("read_errors"), (1, 1, 1))

    def test_diagnostics(self):
        self.assertEqual(self.triples("visible"), (14, 11, 15))
        self.assertEqual(self.triples("supported"), (12, 11, 14))
        self.assertEqual(self.triples("review")[-1], 5)
        self.assertEqual(self.triples("review_correct")[-1], 0)
        self.assertEqual(self.triples("bge_repeat")[-1], 1)
        self.assertEqual(self.triples("bge_zero")[-1], 1)

    def test_discordances(self):
        self.assertEqual(exact(0, 0), 1)
        self.assertEqual(exact(0, 5), 0.0625)
        self.assertEqual(exact(1, 3), 0.625)
        diff = self.stats["changes"]["v6-v5"]
        self.assertEqual(diff["gained"], [21])
        self.assertEqual(diff["lost"], [2, 19])
        self.assertEqual(diff["p_exact"], 1)
        self.assertEqual(diff["net"]["leave_one_out"], [-18551, 93312])
        self.assertEqual(diff["net"]["delta"], 14041)
        self.assertEqual(diff["dispatched"]["delta"], 0)


if __name__ == "__main__":
    unittest.main()
