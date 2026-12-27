"""Equivalence of the operational decision against the frozen audit comparator."""
import random
from types import SimpleNamespace
import unittest

from .intent import Intents
from .runtime import RoutedIntents, route
from .test_intent import near


class Tests(unittest.TestCase):
    def test_no_cross_bucket_vectors(self):
        def reject(_):
            raise AssertionError("Vector not needed")
        bank = RoutedIntents(reject)
        for i, q in enumerate(("East Grove 5", "East Grove 8", "West Grove 5",
                               "East Grove 5", "East Grove 5"), 1):
            d = bank.predict(i, q, 5)
        self.assertEqual((d.kind, d.prior), ("exact", 4))
        self.assertFalse(bank.encoded)

    def test_differential(self):
        rng = random.Random(131)
        choices = ["Iris ship price", "Iris ship cost", "Iris travel cost",
                   "Iris 10", "Iris 12", "Iris author", "Iris writer",
                   "Iris[title]", "Iris[body]", "same", "age", "born", "father"]
        for encode in (near, None):
            for _ in range(15):
                reference, routed = Intents(encode), RoutedIntents(encode)
                for step in range(1, 81):
                    args = step, rng.choice(choices), rng.choice((2, 5))
                    a = reference.predict(*args)
                    b = routed.predict(*args)
                    self.assertEqual(a.repeated, b.repeated)
                    if a.repeated:
                        self.assertEqual((a.kind, a.prior), (b.kind, b.prior))

    def test_scoped(self):
        box = SimpleNamespace(intents=Intents(near), position=0)
        session = SimpleNamespace(workspace=box)
        self.assertIs(route(session), box.intents)
        with self.assertRaises(ValueError):
            route(session)


if __name__ == "__main__":
    unittest.main()
