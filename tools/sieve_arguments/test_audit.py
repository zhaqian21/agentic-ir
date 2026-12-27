"""Tests for audit units and diagnostic counts."""
import json
import unittest

from tools.sieve_arguments.audit import inspect_steps


def parse(raw):
    obj = json.loads(raw)
    return obj["name"], obj.get("arguments", {})


def step(raw, observation="empty query", finish="stop"):
    return dict(action="search_s", observation=observation, raw_output=raw, finish_reason=finish)


FLAT = '{"name":"search_s","query":"abc"}'
VALID = '{"name":"search_s","arguments":{"query":"abc"}}'


class Audit(unittest.TestCase):
    def test_one_branch_multiple_isolated_calls(self):
        sample = [step(VALID, "results"), step(FLAT), step(FLAT), step(VALID, "results")]
        counts, first = inspect_steps(sample, parse)
        self.assertEqual(first, 2)
        self.assertEqual(counts, dict(episodes=1, turns=4, searches=4, empty=2,
                                      repaired_empty=2, unresolved_empty=0, other_changes=0,
                                      affected=1))

    def test_empty_not_repaired_by_guessing(self):
        counts, first = inspect_steps([step('{"name":"search_s"}'), step(FLAT, finish="length"),
                                       {"action": "budget"}, step(FLAT)], parse)
        self.assertEqual(first, 0)
        self.assertEqual(counts["turns"], 3)
        self.assertEqual(counts["unresolved_empty"], 3)

    def test_detect_unexpected_change(self):
        counts, first = inspect_steps([step(FLAT, "already successful")], parse)
        self.assertEqual(first, 1)
        self.assertEqual(counts["repaired_empty"], 0)
        self.assertEqual(counts["other_changes"], 1)

    def test_no_false_positive_on_nonsearch(self):
        counts, first = inspect_steps([dict(action="answer", raw_output="<answer>ok</answer>",
                                           observation="(episode ended)")], parse)
        self.assertEqual((first, counts["searches"], counts["other_changes"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
