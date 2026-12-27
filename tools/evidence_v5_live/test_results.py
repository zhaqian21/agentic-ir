"""Tests over the published, anonymous live counters."""
from pathlib import Path
import csv
import unittest
from .summarize import ARMS, records, report


class PublishedResults(unittest.TestCase):
    def test_ledger(self):
        values = report()
        a, b = values["v4"], values["v5"]
        self.assertEqual(a["calls"] + b["calls"], 153)
        self.assertEqual(a["raw"] + b["raw"], 972245)
        self.assertEqual(a["cached"] + b["cached"], 882501)
        self.assertEqual(values["net_total"], 89744)
        self.assertEqual((a["net"], b["net"]), (46117, 43627))
        self.assertEqual(sum(values["net_delta_by_pair"]), -2490)
        self.assertEqual(values["net_lower_equal_higher"], [4, 0, 2])
        changes = list(values["leave_one_out_saved_pct"].values())
        self.assertLess(min(changes), 0)
        self.assertGreater(max(changes), 0)

    def test_sampling_and_calls(self):
        rows = records()
        for t in rows:
            self.assertLess(t["first_output_diff"], t["first_input_diff"])
            if t["first_diff"]:
                self.assertLess(t["first_output_diff"], t["first_diff"])
            self.assertEqual(t["em"], int(t["pair"] == 3))
            self.assertEqual(t["skipped"] + t["repairs"] + t["empty"], 0)
            self.assertEqual(t["returned"] + t["syntax"], t["actual"])
        self.assertEqual(sum(r["probe"] for r in rows), 4)
        self.assertEqual(sum(r["excerpt"] for r in rows), 3)

    def test_search_returns(self):
        with Path(__file__).with_name("search-yield.csv").open(encoding="utf8") as f:
            data = list(csv.DictReader(f))
        by_key = {(r["arm"], r["pair"]): r for r in records()}
        self.assertEqual(len(data), len(by_key))
        for row in data:
            b = by_key.pop((row["arm"], int(row["pair"])))
            stats = {k: int(v) for k, v in row.items() if k != "arm"}
            self.assertEqual(stats["search"], b["actual"])
            self.assertEqual(stats["repeat_key"], 0)
            self.assertEqual(stats["without_list"], b["syntax"])
            self.assertEqual(stats["no_new_docs"], stats["search"] - stats["new_docs_search"])
            self.assertEqual(stats["no_new_docs"], stats["without_list"] +
                             stats["old_docs_new_excerpt"] + stats["old_docs_same_excerpt"])
        self.assertFalse(by_key)
        for arm, new, seen in zip(ARMS, (34, 35), (104, 103)):
            rows = [t for t in data if t["arm"] == arm]
            self.assertEqual(sum(int(t["new_docs_search"]) for t in rows), new)
            self.assertEqual(sum(int(t["distinct_docs"]) for t in rows), seen)


if __name__ == "__main__":
    unittest.main()
