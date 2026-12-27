"""Synthetic tests only. The embedding stub simulates unsafe high similarity."""
from __future__ import annotations

import unittest

from tools.evidence_v5.test_v5 import listing
from .gain import Ledger
from .intent import Intents, Intent
from .reuse import Reuse, compile_doc


class AlwaysClose:
    def __matmul__(self, other):
        return 0.9999


def near(_):
    return AlwaysClose()


class PredictionTests(unittest.TestCase):
    def compare(self, x, y, k=5):
        bank = Intents(near)
        self.assertFalse(bank.predict(1, x, 5).repeated)
        p = bank.predict(2, y, k)
        self.assertTrue(p.dense_hit)
        return p

    def test_nonadjacent(self):
        bank = Intents(near)
        bank.predict(1, "Mica ferry schedule", 5)
        bank.predict(2, "Birch ferry schedule", 5)
        p = bank.predict(4, "Mica ferry timetable", 5)
        self.assertEqual((p.kind, p.prior), ("semantic", 1))
        self.assertEqual(bank.predict(5, "Mica ferry schedule", 5).kind, "exact")

    def test_alias_without_encoder(self):
        bank = Intents()
        bank.predict(1, "Amber Road author", 5)
        self.assertEqual(bank.predict(2, "Amber Road writer", 5).kind, "alias")

    def test_protect(self):
        for a, b in (
            ("Dune Hill", "Dune Lake"), ("west by east", "east by west"),
            ("Aster 20", "Aster 21"), ("Aster[title]", "Aster[body]"),
            ("Red Hill by Blue Hill", "Blue Hill by Red Hill"),
            ('"Aster Hill"', 'Aster Hill'), ("Pine AND Oak", "Pine OR Oak"),
            ("Fern parent", "Fern father"), ("Mica born", "Mica died"),
            ("Mica is ready", "Mica is not ready"), ("Aster miles", "ocean"),
            ("hours before opening", "hours after opening"), ("date[2012]", "date[2013]"),
        ):
            with self.subTest(a=a, b=b):
                self.assertFalse(self.compare(a, b).repeated)
        self.assertFalse(self.compare("Mica", "Mica", 10).repeated)


class Gains(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger("Who wrote Copper Harbor and what was the population?")
        self.intent = Intent("semantic", 1)

    def record(self, t, snip="A port.", doc="a", flag=" "):
        text = listing(snippet=snip, doc=doc, flag=flag)
        return self.ledger.record(t, self.intent, "Copper Harbor", text, [doc])

    def test_revisit_with_new_evidence(self):
        self.assertTrue(self.record(1).fresh)
        changed = self.record(2, "The author was Dana.")
        self.assertEqual((changed.fresh, changed.revised, changed.links), ((), ("a",), 1))
        self.assertFalse(changed.stalled)
        self.assertTrue(self.record(3, "The author was Dana.").stalled)
        self.assertEqual(self.record(4, "The author was Dana.", doc="b").links, 1)

    def test_fresh_unknown_bridge_or_number(self):
        self.record(1)
        for j, text in enumerate(["A port in 1910.", "A port in 1911.", "A port near Quartz Bay."]):
            g = self.record(j+2, text)
            self.assertEqual(g.links, 0)
            self.assertFalse(g.zero_text)
            self.assertIsNone(g.target)

    def test_fallback_changed_or_opened(self):
        self.record(1, flag="~")
        g = self.record(2)
        self.assertFalse(g.stalled)
        self.assertEqual(g.target.doc, "a")
        self.ledger.read("fetch:\n  [a §body]  The population is 20.")
        self.assertIsNone(self.record(3).target)
        self.assertEqual(self.record(4, "A population of 20.").links, 0)

    def test_malformed_and_stale(self):
        for row in ["ERROR: retry", "search: a  ->  a\nBQL parse error: bad",
                    listing(doc="b"), listing() + "\n  4  c  'Fake'"]:
            g = self.ledger.record(3, self.intent, "Copper Harbor", row, ["a"])
            self.assertFalse(g.valid or g.zero_text or g.stalled)

    def test_opaque_id_invariance(self):
        def run(d):
            ledger = Ledger("Who wrote Copper Harbor?")
            g = [ledger.record(i, self.intent, "Copper Harbor", listing(doc=d, snippet=s), [d])
                 for i, s in enumerate(["A port.", "A port.", "The writer was Dana."], 1)]
            return [(x.stalled, x.links, bool(x.target), len(x.revised)) for x in g]
        self.assertEqual(run("a"), run("random-opaque-473"))


class Box:
    def __init__(self):
        self.calls, self.last_hits = [], []

    def run(self, name, args):
        self.calls.append(name)
        if name == "fetch_s":
            doc = self.last_hits[0]
            return f"fetch:\n  [{doc} §body]  Text for {doc}"
        q = args["query"]
        if q == "fail":
            return "ERROR: temporary"
        doc = q.split()[0]
        self.last_hits = [doc]
        return listing(q=q, doc=doc).replace("expression", compile_doc(q))


class Execution(unittest.TestCase):
    def test_canonical_reuse_restores_ranks_and_echo(self):
        box = Box()
        reuse = Reuse(box)
        run = lambda s: reuse.run("search_s", {"query": s})
        run("Red Hill")
        read = {"rank": 1, "section": "body"}
        a = reuse.run("fetch_s", read)
        run("Blue Hill")
        self.assertNotEqual(a, reuse.run("fetch_s", read))
        self.assertIn("search: Red   Hill  ->", run("Red   Hill"))
        self.assertEqual(a, reuse.run("fetch_s", read))
        self.assertEqual(box.last_hits, ["Red"])
        self.assertEqual(box.calls, ["search_s", "fetch_s"] * 2)
        self.assertEqual(dict(reuse.stats), dict(restored=1, search_hit=1,
                                                surface_changed=1, fetch_hit=1))

    def test_no_similarity_skip(self):
        box = Box()
        reuse = Reuse(box)
        for q, k in [("Stone timetable", 5), ("Stone schedule", 5), ("Stone timetable", 6),
                     ("fail", 5), ("fail", 5)]:
            reuse.run("search_s", {"query": q, "k": k})
        self.assertEqual(len(box.calls), 5)

    def test_wrong_document_or_multiple_never_reused(self):
        box = Box()
        box.last_hits = ["a"]
        reuse = Reuse(box)
        for spec in ([[1, "body"], [1, "other"]], [["a", "body"]], [[2, "body"]]):
            for _ in range(2):
                reuse.run("fetch_s", {"specs": spec})
        self.assertEqual(len(box.calls), 6)


if __name__ == "__main__":
    unittest.main()
