"""Checks on the two independent baseline arms and their matched comparison."""
import unittest

from . import baselines as b
from . import report as previous


class Baselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = b.load()
        cls.prior = previous.load()
        cls.result = b.report(cls.rows, cls.prior)

    def numbers(self, key, group="planned"):
        return tuple(self.result[group][a][key] for a in b.ARMS)

    def test_slots(self):
        self.assertEqual(self.numbers("n"), (30, 30, 30, 30, 30))
        self.assertEqual(self.numbers("complete"), (29, 30, 30, 30, 30))
        self.assertEqual(self.result["incomplete"]["stock"], [21])
        self.assertEqual(self.numbers("em"), (10, 7, 7, 9, 8))
        self.assertEqual(self.numbers("em", "paired"), (10, 7, 7, 9, 7))
        self.assertEqual(self.numbers("n", "paired"), (29,)*5)
        self.assertEqual(self.numbers("n", "no_overlap_paired"), (22,)*5)
        self.assertEqual(self.numbers("em", "no_overlap_paired"), (9, 6, 6, 8, 6))
        self.assertEqual(self.result, b.report(self.rows[::-1], self.prior[::-1]))

    def test_usage(self):
        self.assertEqual(self.numbers("net"), (259752, 349926, 283109, 216598, 230639))
        self.assertEqual(self.numbers("net", "paired"), (233847, 346326, 280640, 213027, 226056))
        self.assertEqual(self.numbers("calls")[:2], (401, 395))
        self.assertEqual(sum(self.numbers("net")[:2]), 609678)
        self.assertEqual(sum(self.numbers("net")), 1340024)
        self.assertEqual(self.numbers("net", "paired_without_longest_fix")[:2], (226062, 221763))

    def test_search(self):
        self.assertEqual(self.numbers("dispatched"), (305, 300, 282, 270, 270))
        self.assertEqual(self.numbers("dispatched", "paired"), (286, 297, 277, 266, 263))
        self.assertEqual(self.numbers("nonempty", "paired"), (249, 297, 277, 266, 263))
        self.assertEqual(self.numbers("tools", "paired"), (344, 359, 352, 335, 332))
        self.assertEqual(self.numbers("reads"), (65, 62, 75, 73, 71))
        self.assertEqual(self.numbers("rank")[0], 365)
        self.assertEqual(self.numbers("rank", "paired")[0], 342)

    def test_repair_scope(self):
        keys = {(r["arm"], r["num"]): r["eligible"] for r in self.rows if r["eligible"]}
        self.assertEqual(keys, {("stock", 12): 14, ("stock", 14): 23, ("fix", 14): 1})
        self.assertEqual(self.numbers("repairs")[:2], (0, 1))
        self.assertEqual(self.numbers("forced")[:2], (0, 1))
        self.assertTrue(all(not r["rank"] for r in self.rows if r["empty"]))

    def test_contrasts(self):
        v5 = self.result["changes"]["v5-stock"]
        self.assertEqual(v5["gained"], [2])
        self.assertEqual(v5["lost"], [22, 29])
        self.assertEqual(v5["net"]["delta"], -20820)
        self.assertEqual(v5["net"]["leave_one_out"], [-61801, 3024])
        self.assertEqual(v5["p_exact"], 1)
        self.assertEqual(self.result["changes"]["v5-fix"]["net"]["delta"], -133299)

    def test_invalid_rows(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                b.join(rows, self.prior)
        for k in ("overlap", "complete", "tools", "net", "cached", "rank", "eligible", "em"):
            with self.subTest(key=k), self.assertRaises(ValueError):
                b.join([dict(self.rows[0], **{k: self.rows[0][k]+2}), *self.rows[1:]], self.prior)


if __name__ == "__main__":
    unittest.main()
