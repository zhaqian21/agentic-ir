"""Check the fixed-action runner and the separation of evidence from echoes."""
from types import SimpleNamespace
import unittest

from tools.evidence_v4.compact import wrap
from .measure import fragments, score
from .replay import Case, replay
from .sieve import one_document
from .test_v5 import listing, source


def metric(text, answer, kind="fetch_s"):
    step = SimpleNamespace(name=kind)
    first = [dict(role="system", content=""), dict(role="user", content=answer)]
    reply = [dict(role="assistant", content=answer), dict(role="user", content=wrap(text))]
    tape = SimpleNamespace(prompts=[first, first + reply], steps=[step])
    return score(tape, answer, {"a"})


class Tests(unittest.TestCase):
    def test_gold_never_from_query_or_meta(self):
        for label in ["Waterwheel", "secret-id", "Type"]:
            row = listing(doc="secret-id", q="Waterwheel")
            self.assertEqual(metric(row, label, "search_s")["literal"], 0)
        self.assertEqual(metric(listing(), "Copper Harbor", "search_s")["earliest"], 2)
        self.assertEqual(metric("fetch:\n  [a §Piano]  Music.", "Piano")["literal"], 0)

    def test_distinct_sources(self):
        extra = listing() + "\n[additional excerpt] [a §body]\n## Science\nA beacon."
        result = metric(extra, "beacon", "search_s")
        self.assertEqual(result["extra_supported"], 1)
        self.assertEqual(result["used_gold"], 1)
        self.assertEqual(metric("fetch:\n  [b §C]  A beacon.", "beacon")["supported"], 0)
        self.assertEqual(metric("fetch:\n  [b §C]  A beacon.", "beacon")["literal"], 1)

    def test_no_join(self):
        for text in ("fetch:\n  [a §C]  East\n[…]\nHill",
                     "fetch:\n  [a §C]  East\n  [b §D]  Hill",
                     "fetch:\n  [a §C]  East\n## Hill\nMore info"):
            self.assertFalse(metric(text, "East Hill")["literal"])
        self.assertFalse(list(fragments("fetch_s", wrap(
            "fetch:\n  [a §C]  [same passage as tool result 1]"))))

    def test_unrequested_tail(self):
        raw = '<tool_call>{"name":"search_s","arguments":{"query":"Copper Harbor"}}</tool_call>'
        row = dict(action="search_s", args=dict(query="Copper Harbor"),
                   observation=listing(q="Copper Harbor"), raw_output=raw, hit_ids=["a"],
                   prompt_tokens=10, completion_tokens=5)
        case = Case("Where did Copper Harbor build its observatory?", [row], {}, partial=True)
        base, edited = [replay(case, a, reader=one_document({"a": source()})) for a in ("v4", "v5")]
        self.assertEqual(base.hashes, edited.hashes)
        self.assertEqual(len(edited.lengths), 1)
        self.assertGreater(edited.tail, base.tail)
        self.assertIsNone(edited.trajectory)
        self.assertEqual(score(edited, "East Hill", {"a"})["literal"], 0)


if __name__ == "__main__":
    unittest.main()
