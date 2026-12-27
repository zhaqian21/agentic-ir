"""Compare against the actual SIEVE renderer, with synthetic multilingual content."""
from dataclasses import replace
from random import Random
import unittest

from agent_search.corpus.units import CodeUnit

from .check_adapter import fixture
from .listing import Listing, reuse_words


class ListingChecks(unittest.TestCase):
    def test_random_original_fields_and_excerpts(self):
        rng = Random(73)
        _, _, box = fixture()
        tool = box["search_s"]
        listing = Listing(tool, word_budget=64)
        samples = ["NewLake", "Blue_Bay", "2026-08-29", "大湖", "münchen", "δelta",
                   "A.B", "OLD", "A1-b3", "a" * 120, "can't", "🌊", " \n ", "l’été"]
        for i in range(300):
            body = " ".join(rng.choices(samples, k=rng.randint(0, 250)))
            unit = CodeUnit(f"doc{i}", "", "blue", 1, 1, "fallback word",
                            body=body, section="river", title="New Lake",
                            metadata={"author": "writer", "date": "2026", "infobox": "Color: blue"})
            for _ in range(2):
                terms = rng.choices(["lake", "new", "old", "OLD", "2026", "δelta", "大湖",
                                     "münchen", "a", "river", "writer", "blue", "none", "fallback"],
                                    k=rng.randint(0, 8))
                width = rng.randint(1, 64)
                self.assertEqual(listing.matched(unit, terms), tool._matched_fields(unit, terms))
                self.assertEqual(listing.excerpt(unit, terms, width), tool._best_line(unit, terms, width))
            self.assertLessEqual(listing._used, 64)
        self.assertEqual(listing.hits, 300)

    def test_changed_query_still_selects_new_evidence(self):
        _, _, box = fixture()
        tool = box["search_s"]
        q = CodeUnit("doc", "", "", 1, 1, "", body="north ocean " + "blue " * 20 + "south bay")
        with reuse_words(box) as stats:
            self.assertIn("north", tool._best_line(q, ["north"], 4))
            self.assertIn("south", tool._best_line(q, ["south"], 4))
            other = replace(q, body="rainy valley")
            self.assertEqual(tool._best_line(other, [], 4), "rainy valley")
            self.assertEqual(stats.misses, 2)
        self.assertNotIn("_best_line", vars(tool))
        self.assertNotIn("_matched_fields", vars(tool))

    def test_tool_exception_restores_original_methods(self):
        _, _, box = fixture()
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with reuse_words(box):
                raise RuntimeError("cancel")
        self.assertNotIn("_best_line", vars(box["search_s"]))
        self.assertNotIn("_matched_fields", vars(box["search_s"]))


if __name__ == "__main__":
    unittest.main()
