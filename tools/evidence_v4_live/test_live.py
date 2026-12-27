"""Check the published aggregates and fail on damaged or duplicated pairs."""
import csv
import tempfile
import unittest
from pathlib import Path

from tools.evidence_v4_live.summarize import TABLE, paired, report


class LiveResults(unittest.TestCase):
    def test_published(self):
        data = report()
        self.assertEqual(data["both_net"], 78470)
        self.assertEqual(data["earlier_output_differences"], 5)
        self.assertEqual((data["answers_improved"], data["answers_lost"]), (0, 0))
        primary = data["primary"]
        self.assertEqual(primary["net_reduction_percent"], 28.20)
        self.assertEqual(primary["raw_change_percent"], 3.14)
        self.assertEqual(data["leave_one_pair_out_range"], [12.05, 39.86])
        fields = ("em", "net", "calls", "search", "empty", "results", "fetch", "rank")
        for arm, expected in (("v3", (1, 45674, 72, 55, 0, 53, 11, 71)),
                              ("v4", (1, 32796, 110, 89, 57, 32, 15, 42))):
            self.assertEqual(tuple(primary[arm][k] for k in fields), expected)

    def test_sensitivity_is_paired(self):
        data = report()["diagnostic_without_empty_pairs"]
        self.assertEqual(data["net_reduction_percent"], 19.97)
        for arm, expected in (("v3", (5, 35754, 41, 8)), ("v4", (5, 28615, 32, 15))):
            self.assertEqual(tuple(data[arm][k] for k in ("n", "net", "search", "fetch")), expected)

    def test_reject_broken_data(self):
        with TABLE.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for invalid in (rows[1:], rows + rows[:1], [dict(rows[0], net="0")] + rows[1:],
                            [dict(rows[0], syntax="1")] + rows[1:]):
                with path.open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(invalid)
                with self.assertRaises(ValueError):
                    paired(path)


if __name__ == "__main__":
    unittest.main()
