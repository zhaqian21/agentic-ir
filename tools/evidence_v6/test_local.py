"""Optional local semantic smoke tests. These sentences are development examples."""
from __future__ import annotations

import os
import unittest

from .intent import Intents, LocalBGE


@unittest.skipUnless(os.environ.get("V6_BGE_DIR"), "Set V6_BGE_DIR to the existing snapshot")
class Local(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encode = LocalBGE(os.environ["V6_BGE_DIR"])

    def test_paraphrases(self):
        for a, b in [
                ("Riverside ferry timetable", "Riverside ferry schedule"),
                ("How tall is Silver Tower", "Silver Tower height"),
                ("Amber shipping cost", "Amber freight cost"),
                ("Silver Bell inventor", "Who invented Silver Bell")]:
            it = Intents(self.encode)
            it.predict(1, a, 5)
            self.assertEqual(it.predict(2, b, 5).kind, "semantic")

    def test_high_similarity_direction(self):
        it = Intents(self.encode)
        it.predict(1, "Green Road to Red Road", 5)
        other = it.predict(2, "Red Road to Green Road", 5)
        self.assertGreater(other.cosine, .90)
        self.assertFalse(other.repeated)

    def test_never_truncate(self):
        self.assertIsNone(self.encode("air " * 600))


if __name__ == "__main__":
    unittest.main()
