"""Check the numerical report and missing-outcome handling."""
import unittest
from unittest.mock import patch

from tools.sieve_arguments import summarize


class ExperimentalResults(unittest.TestCase):
    def test_dev_replaces_only_one_changed_path(self):
        sample = summarize.report()["diagnostic_dev6"]
        self.assertEqual([r["net"] for r in sample["rows"]], [45674, 32796, 34093])
        self.assertEqual(sample["net_reduction_vs_v3"], 25.36)
        self.assertEqual(sample["search_reduction_vs_v3"], 23.64)

    def test_offline_coverage(self):
        r = summarize.report()["offline"]
        self.assertEqual(r["same_episodes"] + r["changed_episodes"], 112)
        self.assertEqual((r["empty"], r["repaired_empty"], r["other_changes"]), (84, 83, 0))
        self.assertEqual((r["same_calls"], r["same_decisions"]), (1372, 840))

    def test_billing_and_separate_outcomes(self):
        r = summarize.report()["live"]
        self.assertEqual((r["reported_calls"], r["reported_net"]), (42, 50596))
        self.assertEqual((r["new_net"], r["supplement"], r["shared_net"]), (50493, 103, 2158))
        self.assertEqual((r["primary_answered"], r["extra_answered"], r["blocked"]), (1, 1, 1))
        self.assertEqual((r["search"], r["fetch"], r["empty"], r["syntax"]), (40, 3, 0, 5))

    def test_reject_counting_unobserved_answers_as_incorrect(self):
        original = summarize.table

        def altered(name):
            rows = original(name)
            if name == "online.csv":
                rows[0]["primary_correct"] = 0
            return rows

        with patch.object(summarize, "table", altered):
            with self.assertRaisesRegex(ValueError, "unscored"):
                summarize.report()


if __name__ == "__main__":
    unittest.main()
