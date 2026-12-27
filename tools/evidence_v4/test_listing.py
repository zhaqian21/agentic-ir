"""Independent brute-force comparisons of the sparse window search."""
from collections import defaultdict
from itertools import product
from random import Random
import unittest

from tools.evidence_v4.listing import earliest


class WindowSweepTests(unittest.TestCase):
    def compare(self, words, terms, width):
        positions = defaultdict(list)
        for i, word in enumerate(words):
            for t in word:
                positions[t].append(i)
        wanted = {t.lower() for t in terms}
        def matches(i):
            seen = set().union(*words[i:i+width])
            return len(seen & wanted)
        expected = max(range(max(1, len(words)-width+1)), key=matches)
        self.assertEqual(earliest(positions, terms, len(words), width), expected)

    def test_exhaustive_small_cases(self):
        for size in range(6):
            for words in product([(), ("a",), ("b",), ("a", "b")], repeat=size):
                for width in range(1, size+2):
                    self.compare(words, ["A", "b", "b", "missing"], width)

    def test_overlap_earliest_tie_and_repeated_terms(self):
        rng = Random(73)
        for _ in range(300):
            words = [rng.sample("abcd", rng.randrange(4)) for _ in range(rng.randint(1, 100))]
            self.compare(words, rng.choices("abcxy", k=rng.randint(0, 8)), rng.randint(1, 32))

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            earliest({}, (), 0, 0)
