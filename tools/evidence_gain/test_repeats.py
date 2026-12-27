"""Checks for fresh continuations and their accounting, separate from the development replay."""
import unittest

from tools.evidence_gain.evaluate import HERE, table
from tools.evidence_gain.repeats import FORKS, load, summarize


class PairedContinuations(unittest.TestCase):
    def test_observed_pairs(self):
        report = summarize(load())
        self.assertEqual((report["questions"], report["pairs"]), (5, 10))
        self.assertEqual((report["wins"], report["losses"], report["ties"]), (0, 0, 10))
        for arm, calls, net in (("bm25", 160, 131330), ("v2", 161, 146985)):
            row = report["arms"][arm]
            self.assertEqual((row["n"], row["em"], row["grounded_em"]), (10, 2, 2))
            self.assertEqual((row["new_calls"], row["net"]), (calls, net))
            self.assertEqual(row["logical_net"] - net, 23072)
            self.assertEqual([r[arm]["em"] for r in report["rounds"].values()], [1, 1])
            self.assertEqual(report["by_question"][74][arm]["em"], 2)
        self.assertEqual(report["new_net"], 278315)

    def test_forks_match_development_tables(self):
        known = [(int(r["num"]), int(r["call"])) for r in table(HERE / "paths.csv")
                 if r["arm"] == "bm25" and int(r["num"]) in FORKS]
        self.assertEqual(sorted(known), sorted(FORKS.items()))

    def test_missing_or_duplicate_continuation(self):
        rows = load()
        for broken in (rows[:-1], rows[:-1] + [rows[0]]):
            with self.assertRaises(ValueError):
                summarize(broken)

    def test_mismatched_history_or_usage(self):
        rows = load()
        for key, value in (("prefix_net", "1"), ("fork", "99"), ("cached", "99999999"),
                           ("em", "2"), ("new_calls", "0"), ("first_literal", "-1")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize([dict(rows[0], **{key: value})] + rows[1:])
