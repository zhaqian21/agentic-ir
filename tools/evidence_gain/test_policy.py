"""Synthetic policy checks run without a corpus, upstream package or API."""
from dataclasses import replace
import json
import math
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

from tools.evidence_gain import adapter
from tools.evidence_gain.context import Candidate
from tools.evidence_gain.model import Model
from tools.evidence_gain.search import SEARCH_FEATURES, SearchState
from tools.evidence_gain.signals import FEATURES, extract, protect
from tools.evidence_gain.supervision import Witnesses, align


def example(**overrides):
    c = Candidate(
        "Where is Northport located?", "Northport[title]", ("Northport",), "Northport",
        "Geography", "A port town", "", ("History", "Geography"), 1, "Northport", False,
        0.91, 0.31, search_features=(0,) * len(SEARCH_FEATURES))
    return replace(c, **overrides)


def optimistic():
    return Model((10,) + (0,) * len(FEATURES), (-10,) + (0,) * len(SEARCH_FEATURES),
                 (-10,) + (0,) * len(FEATURES))


class SignalTests(unittest.TestCase):
    def test_new_entity_beats_any_read_score(self):
        for query in ["Bluewater[title]", "bluewater[tiab]", '"Blue Water" AND county[body]',
                      "Northport[title] OR Hampton[title]", "São Paulo", "O’Connor[body]",
                      "Northport[title] AND 1988[body]", "香港[title]"]:
            with self.subTest(query=query):
                d = optimistic().decide(example(search=query))
                self.assertGreater(d.gain, .9)
                self.assertFalse(d.change)
        self.assertTrue(optimistic().decide(example()).change)

    def test_previously_seen_is_not_previously_queried(self):
        self.assertEqual(protect("Bluewater[title]", ("Northport",), "port of bluewater"), "visible-entity")
        self.assertEqual(protect("bluewater", ("Northport",), "port of bluewater"), "visible-term")
        self.assertEqual(protect("Bluewater[title]", ("Bluewater[body]",), "bluewater"), "")
        self.assertEqual(protect("New Town", ("New[title] OR Town[title]",), ""), "new-entity")
        self.assertEqual(protect("Northport[TITLE]", ("Northport",), ""), "")
        self.assertEqual(protect('"Blue Water"', ("Blue Water",), ""), "exact-phrase")

    def test_refocus_and_disambiguation(self):
        self.assertEqual(extract(example(queries=("Northport", "Lakeside"),
                                         search="Lakeside[title]"))[0], "other-target")
        self.assertEqual(extract(example(title="Northport (season 2)",
                                         external_text="2 houses on the shore"))[0], "ambiguous-page")
        self.assertEqual(extract(example(title="Northport (Jane Avery album)"))[0], "ambiguous-page")
        self.assertEqual(extract(example(title="Northport (town)"))[0], "")
        self.assertEqual(extract(example(title="Northport Junction", seen_text="Northport Junction"))[0],
                         "unconfirmed-page")
        self.assertEqual(extract(example(title="Northport Junction",
                                         external_text="The line ends in Northport Junction"))[0], "")

    def test_query_state_updates_only_after_observation(self):
        state = SearchState("Where is Northport?")
        state.search("Northport", [Obj(doc="a", title="Northport", snippet="A seaside town")])
        q = "Bluewater[title]"
        before = state.features(q)
        self.assertEqual(before, state.features(q))
        state.fetch([("a", "geography", "On the river Bluewater")])
        after = state.features(q)
        self.assertGreater(after[SEARCH_FEATURES.index("new_evidence")],
                           before[SEARCH_FEATURES.index("new_evidence")])
        self.assertEqual(after[SEARCH_FEATURES.index("after_fetch")], 1)

    def test_nonfinite_or_wrong_shape(self):
        with self.assertRaises(ValueError):
            Model.load().decide(example(read_score=math.nan))
        with self.assertRaises(ValueError):
            Model.load().decide(example(search_features=()))
        with self.assertRaises(ValueError):
            Model((), (), ())


class LabelTests(unittest.TestCase):
    def test_unique_match_only(self):
        example = {"paragraphs": [{"idx": 6, "title": "Northport"}],
                   "question_decomposition": [{"paragraph_support_idx": 6, "answer": "Cedar City"}]}
        self.assertEqual(align(example, {"a": "northport"}), ({"a": ["cedar city"]}, 1))
        self.assertEqual(align(example, {"a": "Northport", "b": "NORTHPORT"}), ({}, 0))

    def test_score_before_update_and_no_self_leakage(self):
        ref = Witnesses("Which port?", {"a", "b"}, {"a": ["bluewater"], "b": ["cedar city"]})
        ref.observe_search([Obj(doc="a", title="Northport", snippet="A seaside town")])
        read = ("a", "geography", "On the river Bluewater")
        search = [Obj(doc="b", title="Lake", snippet="Near Cedar City")]
        labels = ref.compare(read, search)
        self.assertEqual(labels, ref.compare(read, search))
        self.assertTrue(labels.read_clue and labels.new_support and labels.search_clue)
        ref.observe_fetch([read])
        after = ref.compare(read, search)
        self.assertFalse(after.read_clue or after.useful_read)
        self.assertTrue(after.search_clue)
        ref.observe_search(search)
        self.assertFalse(ref.compare(read, search).useful_search)

    def test_no_reward_for_header_wrong_doc_or_empty(self):
        ref = Witnesses("Where?", {"a"}, {"a": ["bluewater"]})
        for read in [("a", "history", ""), ("a", "infobox", "title=Bluewater"),
                     ("b", "history", "Bluewater"), ("a", "history", "Bluewaters")]:
            self.assertFalse(ref.compare(read, []).read_clue)
        self.assertFalse(ref.compare(("a", "history", ""), []).useful_read)


class AdapterTests(unittest.TestCase):
    def make(self, mode="apply", **kw):
        self.inner = Obj(propose=Mock(return_value=" original "), last_finish_reason="stop")
        self.log = Mock()
        self.task = Obj(query="Where is Northport located?")
        return adapter.GainPolicy(self.inner, None, self.log, mode=mode, model=optimistic(), **kw)

    def test_at_most_one_and_forwarding(self):
        p = self.make()
        p.system = "context"
        self.assertEqual(self.inner.system, "context")
        with patch.object(adapter, "first_nomination", return_value=(Obj(
                rank=1, section="Geography", doc="a"), example())) as nominate:
            raw = p.propose(self.task, [])
            self.assertEqual(json.loads(raw.removeprefix("<tool_call>").removesuffix("</tool_call>")),
                             {"name": "fetch_s", "arguments": {"rank": 1, "section": "Geography"}})
            self.assertEqual(p.propose(self.task, []), " original ")
            self.assertEqual(nominate.call_count, 1)
            self.assertEqual(self.inner.propose.call_count, 2)
            self.assertEqual(self.log.call_args.args[2:], (" original ", raw))

    def test_veto_never_defers_to_a_later_unobserved_fork(self):
        p = self.make()
        with patch.object(adapter, "first_nomination", return_value=(
                Obj(rank=1, section="Geography", doc="a"), example(search="Lakeside"))) as nominate:
            for _ in range(2):
                self.assertEqual(p.propose(self.task, []), " original ")
            self.assertEqual(nominate.call_count, 1)
            self.assertFalse(self.log.call_args.args[1].change)

    def test_off_observe_limits_and_unrelated_actions(self):
        with patch.object(adapter, "first_nomination", side_effect=AssertionError):
            self.assertEqual(self.make("off").propose(self.task, []), " original ")
            self.assertEqual(self.make(max_steps=1).propose(self.task, []), " original ")
            p = self.make()
            self.assertEqual(p.propose(self.task, [Obj(name="budget")]), " original ")
            p.last_finish_reason = "length"
            self.assertEqual(p.propose(self.task, []), " original ")
        choice = Obj(rank=1, section="Geography", doc="a")
        for mode, x in (("observe", example()), ("apply", None)):
            with patch.object(adapter, "first_nomination", return_value=(choice, x)):
                self.assertEqual(self.make(mode).propose(self.task, []), " original ")
                self.assertEqual(self.log.call_count, 1)


if __name__ == "__main__":
    unittest.main()
