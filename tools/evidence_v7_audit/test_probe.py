import unittest

from .probe import Fragment as F, nominations


class NominationTests(unittest.TestCase):
    def test_no_cards(self):
        self.assertEqual(nominations([], set()), (None, None))

    def test_only_external_sources(self):
        items = [F("a", "title", "South Lake"), F("a", "snippet", "South Lake is a park."),
                 F("b", "title", "North Station"), F("c", "fetch", "Take the train to NORTH Station.")]
        self.assertEqual(nominations(items, set()), ("a", "b"))
        self.assertEqual(nominations(items, {"b"}), ("a", None))

    def test_read_title_excluded(self):
        for kind in ("fetch", "extra"):
            items = [F("a", "title", "Lower Bridge"), F("a", kind, "Bridge repairs")]
            self.assertEqual(nominations(items, set()), (None, None))

    def test_cannot_join_sources(self):
        items = [F("a", "title", "Stone Garden"), F("b", "snippet", "stone"),
                 F("c", "snippet", "garden"), F("d", "snippet", "Stone Gardens")]
        self.assertEqual(nominations(items, set()), ("a", None))

    def test_tie_break_and_label_permutation(self):
        for left, right in (("z", "a"), ("k", "m")):
            items = [F(left, "title", "East Dock"), F(right, "title", "Old Mill"),
                     F("d", "snippet", "East Dock and Old Mill"), F("d", "fetch", "Old Mill " * 4)]
            self.assertEqual(nominations(items, set()), (left, left))
            items.append(F("s", "snippet", "the Old Mill"))
            self.assertEqual(nominations(items, set()), (left, right))

    def test_single_token(self):
        items = [F("a", "title", "Steel"), F("b", "fetch", "Steel production")]
        self.assertEqual(nominations(items, set()), ("a", None))


if __name__ == "__main__":
    unittest.main()
