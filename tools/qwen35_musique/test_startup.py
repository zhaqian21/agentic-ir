"""Test the first-batch selector using synthetic traces, no JVM or network."""
import json
import tempfile
import unittest
from pathlib import Path

from audit import question_key
from startup import sample


class FirstBatchTests(unittest.TestCase):
    def test_select_by_completion_exclude_copied(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "run").mkdir()
            rows, replies = [], []
            for key, elapsed in [("inherited", 0.1), ("B", 3.1), ("A", 2.7), ("C", 5.0)]:
                rows.append(
                    dict(instance_id=key, question=key, trajectory=[{"action": "search_s"}])
                )
                # A resumed run can carry both the earlier row and its receipts.
                replies.append(
                    dict(
                        phase="agent",
                        question=question_key(key, "2026-01-01"),
                        started=1767225600,
                        elapsed=elapsed,
                    )
                )
            (root / "reused-rows.json").write_text(json.dumps({"rows": {"inherited": "digest"}}))
            for name, items in [("run/rows.jsonl", rows), ("receipts.jsonl", replies)]:
                (root / name).write_text("".join(json.dumps(o) + "\n" for o in items))
            self.assertEqual(list(sample(root, 2)), ["A", "B"])
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                sample(root, 4)


if __name__ == "__main__":
    unittest.main()
