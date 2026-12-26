"""Tests for the information available before a controller decision."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace as Obj
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence_controller.adapter import ReadOnce
from evidence_controller.controller import Proposal, Turn, cards, decide, read_parts

LIST = ("search: Northport\n"
        "  1  d_northport  'Northport'  §[History·Geography·…]  ib[-]  matched: title  » Harbor city")
Q = "Where is Northport located?"
SEARCH = Turn("search_s", LIST, "Northport")
REPEAT = Proposal("search", "Northport")


class PolicyTests(unittest.TestCase):
    def test_only_displayed_sections(self):
        hit = cards(LIST)[0]
        self.assertEqual(hit.headings, ("History", "Geography"))
        self.assertEqual(hit.snippet, "Harbor city")
        action = decide(Q, [SEARCH], REPEAT)
        self.assertTrue(action.change)
        self.assertEqual((action.rank, action.doc, action.section), (1, "d_northport", "Geography"))

    def test_avoid_repeated_read_but_preserve_new_sections(self):
        other = Turn("fetch_s", "fetch:\n  [d_northport §History]  Founded in the past.")
        same = Turn("fetch_s", "fetch:\n  [d_northport §Geography]  On a peninsula.")
        self.assertTrue(decide(Q, [SEARCH, other], REPEAT).change)
        self.assertFalse(decide(Q, [SEARCH, same], REPEAT).change)
        self.assertFalse(decide(Q, [SEARCH], Proposal("fetch", rank=1, section="History")).change)

    def test_empty_result_and_changed_rank(self):
        failed = Turn("search_s", "empty query")
        self.assertFalse(decide(Q, [SEARCH, failed], REPEAT).change)
        swapped = Turn("search_s", LIST.replace("  1  ", "  2  "), "Northport")
        self.assertEqual(decide(Q, [SEARCH, swapped], REPEAT).rank, 2)

    def test_actual_read_label_and_empty_body(self):
        content = "fetch:\n  [d_a §Main (read from rank 2, which has this section)]  facts"
        self.assertEqual(list(read_parts(content)), [("d_a", "main", "facts")])
        for text in ("", "ERROR: unknown", "(no facts on this document: empty)"):
            self.assertEqual(list(read_parts("fetch:\n  [d_a §Main]  " + text))[0][-1], "")

    def test_pass_through(self):
        for kw in (dict(changed=True), dict(steps_left=1), dict(room=False)):
            self.assertFalse(decide(Q, [SEARCH], REPEAT, **kw).change)
        self.assertFalse(decide(Q, [SEARCH, Turn("budget", "answer now")], REPEAT).change)
        self.assertFalse(decide(Q, [], REPEAT).change)
        self.assertFalse(decide(Q, [SEARCH], Proposal("answer", "Island")).change)
        self.assertFalse(decide(Q, [SEARCH], Proposal("unparsed")).change)

    def test_adapter_and_action_history(self):
        raw = "search-again"
        parser = lambda _: ("search_s", {"query": "Northport"})
        task = Obj(query=Q)
        history = [Obj(name=SEARCH.action, args={"query": SEARCH.query}, observation=LIST)]
        def policy(mode):
            wrapped = Obj(propose=lambda *_: raw, system="test", last_finish_reason="stop")
            return ReadOnce(wrapped, parser, lambda *_: None, mode=mode)
        for mode in ("off", "observe"):
            self.assertEqual(policy(mode).propose(task, history), raw)
        live = policy("apply")
        live.system = "updated"
        self.assertEqual(live._base.system, "updated")
        result = live.propose(task, history)
        self.assertEqual(json.loads(result.removeprefix("<tool_call>").removesuffix("</tool_call>")),
                         {"name": "fetch_s", "arguments": {"rank": 1, "section": "Geography"}})
        self.assertEqual(live.propose(task, history), raw)
        another = policy("apply")
        another.last_finish_reason = "length"
        self.assertEqual(another.propose(task, history), raw)


if __name__ == "__main__":
    unittest.main()
