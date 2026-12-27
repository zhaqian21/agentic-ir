import unittest
from copy import deepcopy
from . import results


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first, cls.repaired = results.load()

    def test_frozen_references(self):
        stats = results.summarize(self.first)
        for name, correct, price, search, read, rank in (
            ("draft", 30, 1865303, 1187, 227, 1481),
            ("v8", 28, 2125101, 1270, 302, 1594),
            ("v9", 30, 2026511, 1190, 230, 1486),
        ):
            view = stats["arms"][name]
            self.assertEqual(view["correct"], correct)
            self.assertEqual([view["path"][k] for k in ("net", "search", "read", "rank")],
                             [price, search, read, rank])
        d = stats["diagnostics"]
        self.assertEqual([d[k] for k in ("complete", "old_invalid", "old_citation", "old_bare")],
                         [98, 67, 60, 33])

    def test_panels_and_paired_deltas(self):
        data = results.report()
        for tag, size in (("complete", 98), ("repaired", 100), ("strict", 83),
                          ("pilot", 30), ("extension", 70), ("repaired_strict", 83),
                          ("hop2", 34), ("hop3", 33), ("hop4", 33)):
            self.assertEqual(data[tag]["n"], size)
        for a, b in zip(self.first, self.repaired, strict=True):
            self.assertEqual(a["num"], b["num"])
            self.assertEqual(int(a is b), a["complete"])
            self.assertTrue(b["complete"])
        for group in data.values():
            baseline = group["arms"]["draft"]
            for a in group["arms"].values():
                self.assertEqual(a["correct"]-baseline["correct"], a["fixed"]-a["harmed"])
                p = a["path"]
                self.assertEqual(p["net"], baseline["path"]["net"]+a["extra_net"])
                self.assertEqual(p["net"], p["input"]-p["cached"]+p["output"])

    def test_missing_counterfactual_is_never_scored(self):
        for key in results.POLICIES:
            s = results.bound(self.first, key)
            self.assertEqual(s["known_correct"]+s["pending"], s["upper_correct"])
            self.assertEqual(s["resolved"]+s["pending"], 100)
            self.assertLessEqual(s["upper_correct"], 100)
            self.assertEqual(s["pending"], s["finish"]+s["recheck"])
            self.assertEqual(s["cuts"], sum(s["reasons"].values()))
            self.assertEqual(s["cuts"], s["finish"]+s["abstain"])
            self.assertEqual(s["known_net"]+s["room_vs_draft"], s["old_draft_net"])
            self.assertEqual(s["draft_prefix_net"]+s["avoided_draft_net"], s["old_draft_net"])
            self.assertEqual(s["other_avoided"]+s["largest_avoided"], s["avoided_draft_net"])
        row = deepcopy(self.first[0])
        row["variants"]["main"].update(trigger=1, pending=1, encoded=400)
        for mark in (0, 1):
            row["a_em"] = row["d_em"] = mark
            bound = results.bound([row], "main")
            self.assertEqual((bound["known_correct"], bound["upper_correct"]), (0, 1))
            self.assertEqual(bound["known_net"], row["variants"]["main"]["net"])

    def test_bad_records_fail(self):
        row = self.first[0]
        for invalid in (dict(a_changed=1), dict(a_cached=row["a_input"]+1), dict(d_calls=2),
                        dict(d_f1=2), dict(quote_connected=2)):
            with self.assertRaises(ValueError):
                results.check_row(dict(row, **invalid))
        p = row["variants"]["main"]
        for invalid in (dict(calls=row["a_calls"]+1), dict(search=row["a_search"]+1),
                        dict(policy=4, trigger=1), dict(pending=0, encoded=100),
                        dict(rank=row["a_rank"]+1)):
            with self.assertRaises(ValueError):
                results.check_path(row, dict(p, **invalid))

    def test_post_hoc_extraction_bound(self):
        # The diagnostic cannot alter the first-step route or the fixed score.
        s = results.report()["primary"]["stream"]["main"]
        self.assertEqual([s[k] for k in ("known_correct", "pending", "substring", "can_fall_back",
                                         "possible", "extraction_ceiling")], [28, 18, 2, 1, 3, 31])
        for subset in (self.first, self.repaired):
            for name in results.POLICIES:
                b = results.bound(subset, name)
                self.assertLessEqual(b["known_correct"], b["extraction_ceiling"])
                self.assertLessEqual(b["extraction_ceiling"], b["upper_correct"])


if __name__ == "__main__":
    unittest.main()
