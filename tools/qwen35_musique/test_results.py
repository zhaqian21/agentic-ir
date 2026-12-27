"""Cross-check the published, aggregate-only and question-level numbers offline."""
import csv
import hashlib
import unittest
from collections import Counter
from pathlib import Path

from audit import MODELS, aggregate, read
from cohort import hop, serialize

BASE = Path(__file__).resolve().parent


class PublishedResultsTests(unittest.TestCase):
    def test_4b_against_paired_cohort(self):
        raw = read(BASE / "summary.json")
        self.assertEqual(raw["model"], "Qwen/Qwen3.5-4B")
        self.assertEqual(MODELS[raw["model"]], raw["revision"])
        ids = (BASE / "paired.ids").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(set(ids)), 100)
        self.assertEqual(hashlib.sha256(serialize(ids)).hexdigest(), raw["ids_sha256"])
        rows = []
        with (BASE / "metrics.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                for key in row:
                    if key not in {"instance_id", "stop"}:
                        row[key] = float(row[key]) if key in {"f1", "recall10"} else int(row[key])
                self.assertIn(row["em"], (0, 1))
                self.assertIn(row["answered"], (0, 1))
                self.assertEqual(row["hop"], hop(row["instance_id"]))
                self.assertTrue(0 <= row["f1"] <= 1 and 0 <= row["recall10"] <= 1)
                self.assertTrue(0 <= row["cached"] <= row["prompt"])
                self.assertEqual(row["net"], row["prompt"] - row["cached"] + row["output"])
                self.assertTrue(0 < row["calls"] <= 100)
                self.assertTrue(
                    0 <= row["repeated_actions"] <= row["search"] + row["read"] <= row["calls"]
                )
                rows.append(row)
        self.assertEqual([r["instance_id"] for r in rows], ids)
        self.assertEqual(Counter(r["hop"] for r in rows), {2: 34, 3: 33, 4: 33})
        self.assertEqual(aggregate(rows), raw["all"])
        self.assertEqual(raw["phases"]["agent"], raw["all"]["calls"])
        for h in (2, 3, 4):
            self.assertEqual(aggregate([r for r in rows if r["hop"] == h]), raw["by_hop"][str(h)])


if __name__ == "__main__":
    unittest.main()
