"""Verify accounting, negative findings and rejection of unobservable answers."""
import unittest

from tools.evidence_v3.replay import check_branch, _Tape
from tools.evidence_v3.policy import Review
from tools.evidence_v3.sieve import Event
from tools.evidence_v3.summarize import load, summarize, validate, outcomes_for


class Logs(unittest.TestCase):
    def test_reused_action_must_match(self):
        s = dict(action="search_s", args={"query": "Salt"}, raw_output="search", observation="list")
        alt = dict(action="fetch_s", args={"rank": 1}, raw_output="read", observation="body")
        event = Event(2, Review("read"), None, "search", "read")
        check_branch([s, s], [s, alt], 1, event)
        for changed in (dict(s, raw_output="different"), dict(s, observation="different")):
            with self.assertRaises(ValueError):
                check_branch([s, s], [changed, alt], 1, event)
        with self.assertRaises(ValueError):
            check_branch([s, s], [s, dict(alt, raw_output="other")], 1, event)

    def test_unobserved_result_is_not_reused(self):
        tape = _Tape("s", [dict(action="search_s", args={"query": "one"}, raw_output="x",
                                observation="seen", prompt_tokens=1, completion_tokens=1)])
        tape.propose(None, [])
        with self.assertRaises(ValueError):
            tape.run("search_s", {"query": "different"})

    def test_excludes_missing_even_if_baseline_was_correct(self):
        paths = {(1, "original"): {"em": 1}, (2, "original"): {"em": 0}}
        result = outcomes_for(paths, {1: None, 2: "original"})
        self.assertEqual(result["possible_correct"], [0, 1])
        self.assertEqual(result["baseline_on_known"], 0)
        self.assertNotIn("net", result)


class Audit(unittest.TestCase):
    def setUp(self):
        self.data = [load(n) for n in ("candidates", "outcomes", "horizon", "coverage", "redirects")]

    def test_negative_result_is_preserved(self):
        report = summarize()
        self.assertEqual(report["answers"]["original"], report["answers"]["read"])
        self.assertEqual(report["answers"]["original"]["known_correct"], 21)
        self.assertEqual(report["answers"]["original"]["net"], 1124320)
        self.assertEqual(report["answers"]["v2"]["known_correct"], 22)
        self.assertEqual(report["answers"]["full"], report["answers"]["redirect"])
        self.assertEqual(report["answers"]["full"]["covered"], 92)
        self.assertEqual(report["answers"]["full"]["possible_correct"], [21, 29])
        self.assertNotIn("net", report["answers"]["full"])
        self.assertEqual(report["diagnostic"]["reads"], 0)
        self.assertEqual(report["three_tools"]["v1"]["losses"], 12)
        self.assertEqual(report["single_step"]["bm25"]["all"]["v3"]["advantage"], 9)

    def test_missing_candidate_is_rejected(self):
        self.data[0].pop()
        with self.assertRaises(ValueError):
            validate(*self.data)

    def test_missing_counterfactual_is_rejected(self):
        self.data[-1].pop()
        with self.assertRaises(ValueError):
            validate(*self.data)

    def test_no_borrowing_after_redirect(self):
        missing = next(r for r in self.data[3] if not r["known"])
        missing["known"] = 1
        with self.assertRaises(ValueError):
            validate(*self.data)

    def test_reject_inconsistent_net(self):
        self.data[1][0]["net"] = self.data[1][0]["raw"] + 1
        with self.assertRaises(ValueError):
            validate(*self.data)

    def test_fix_and_original_reported(self):
        pivots = summarize()["redirects"]
        self.assertEqual(pivots["initial"]["baseline"], pivots["fixed"]["baseline"])
        self.assertEqual(pivots["initial"]["changed"]["new_docs"], 39)
        self.assertEqual(pivots["fixed"]["changed"]["new_docs"], 52)
        self.assertEqual(pivots["fixed"]["changed"]["useful"], 0)
        self.assertEqual(pivots["fixed"]["lost_useful"], 0)
