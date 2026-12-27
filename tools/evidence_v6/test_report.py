"""Consistency of the screened files. Runs without the SIEVE checkouts."""
from __future__ import annotations

import unittest

from .report import PRIMARY, load, performance, report


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report()

    def test_balanced(self):
        arms = self.data["arms"]
        for a in PRIMARY:
            self.assertEqual(arms[a]["n"], 100)
            self.assertEqual(arms[a]["calls"], 1280)
            self.assertEqual(arms[a]["searches"], 900)
            self.assertEqual(arms[a]["fetches"], 275)
            self.assertEqual(arms[a]["recall"], 58.75)
        self.assertEqual(self.data["execution"]["exact"] + self.data["execution"]["soft"], 1064)
        self.assertEqual(self.data["sensitivity"]["v4"]["groups"], 75)

    def test_ablation_identity(self):
        arms = self.data["arms"]
        self.assertEqual(arms["no_memo"]["v6_diff"], 0)
        self.assertEqual(arms["no_probe"]["probes"], 0)
        self.assertEqual(arms["no_coach"]["coach"], 0)
        self.assertEqual(arms["no_pack"]["echo"] + arms["no_pack"]["table"], 0)
        for a in ("v6", "no_bge", "no_pack", "no_probe", "no_coach", "no_memo"):
            self.assertGreaterEqual(arms[a]["literal"], arms["v4"]["literal"])
            self.assertGreaterEqual(arms[a]["supported"], arms["v4"]["supported"])

    def test_exactness_and_novelty(self):
        q = self.data["predictions"]
        self.assertEqual(q["valid"] + q["unclassified"], 900)
        self.assertEqual(q["exact"]["count"], q["exact"]["zero"])
        self.assertEqual(q["stalled"]["zero"], q["stalled"]["count"])
        self.assertEqual(q["repeat"]["count"], q["lexical"]["count"] + q["semantic"]["count"])
        self.assertGreater(q["semantic"]["count"], q["semantic"]["zero"])

    def test_assessments(self):
        complete = self.data["subsets"]["complete"]
        for a, s in self.data["checks"].items():
            self.assertEqual(s["error_count"] + s["correct_count"], complete[a]["n"])
            self.assertEqual(s["errors"]["source_identical"] + s["exact"]["source_identical"],
                             complete[a]["unchanged_complete"])
            for k in ("require_link", "review", "absence"):
                self.assertEqual(s[k]["errors_found"] + s[k]["false_alerts"], s[k]["flagged"])

    def test_drift(self):
        rows = load("execution.csv")
        self.assertEqual(sum(r["drift"] for r in rows), 2)
        for a in PRIMARY:
            self.assertEqual(sum(r[a+"_input"] for r in rows)-self.data["arms"][a]["input"], 675)

    def test_execution_profile(self):
        t = performance()
        self.assertEqual((t["steps"], t["complete"]), (1280, 98))
        self.assertEqual(t["classified"], self.data["predictions"]["searches"])
        self.assertLess(t["routed_new_surfaces"], t["audit_new_surfaces"])
        self.assertEqual(t["repeats"], self.data["predictions"]["repeat"]["count"] +
                         self.data["predictions"]["repeat"]["invalid"])


if __name__ == "__main__":
    unittest.main()
