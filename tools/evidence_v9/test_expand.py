"""Checks for the expansion sampler. Synthetic items contain no gold fields."""
import unittest
from collections import Counter
from .expand import QUOTAS, extend
from .sampling import Item


class ExtensionSampling(unittest.TestCase):
    def setUp(self):
        self.held = {"held"}
        self.seen = {"seen"}
        self.pilot = {"pilot"}
        self.reserved = {"reserved"}
        self.items = [
            Item("held", "held text", ("old", "new")),
            Item("seen", "history", ("old", "history")),
            Item("pilot", "pilot text", ("p", "q")),
            Item("reserved", "dev text", ("dev", "r")),
            Item("copy", "  Held TEXT!", ("x", "y")),
            Item("bad2", "two", ("old", "a")),
            Item("bad3", "three", ("b", "old", "c")),
            Item("bad4", "unseen component", ("new", "d", "e", "f")),
            Item("last", "held ending", ("g", "h", "i", "old")),
            Item("allowed", "historical bridge", ("j", "old", "k", "l")),
        ]
        for h, n in QUOTAS.items():
            for i in range(n - int(h == 4)):
                key = f"case{h}_{i}"
                self.items.append(Item(key, key, tuple(f"{key}/{j}" for j in range(h))))

    def sample(self, items):
        return extend(items, self.seen, self.pilot, self.held, self.reserved)

    def test_protected_components(self):
        ids, meta = self.sample(self.items)
        self.assertEqual(self.sample(self.items[::-1]), (ids, meta))
        self.assertEqual(len(set(ids)), 70)
        self.assertEqual(Counter(meta["hops"]), QUOTAS)
        self.assertEqual(set(ids), {"allowed"} | {q.key for q in self.items if q.key.startswith("case")})
        self.assertEqual(meta["held_endings"], 0)
        self.assertEqual(meta["prior_exposed"], meta["after_exposed"])
        self.assertEqual(meta["strict_increment"], 69)

    def test_never_fill_by_violating_holdout(self):
        with self.assertRaises(ValueError):
            self.sample([q for q in self.items if q.key != "allowed"])

    def test_prefer_unshared_even_when_historical_bridge_is_allowed(self):
        clean = Item("clean", "isolated", ("one", "two", "three", "four"))
        ids, meta = self.sample(self.items+[clean])
        self.assertNotIn("allowed", ids)
        self.assertEqual(meta["strict_increment"], 70)

    def test_keep_pilot_separate(self):
        self.pilot.add("held")
        with self.assertRaises(ValueError):
            self.sample(self.items)


if __name__ == "__main__":
    unittest.main()
