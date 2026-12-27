import unittest

from .probe import Fragment
from .windows import LIMIT, SLOTS, Window, select, windows


class Codec:
    """One token per byte, including inside a Unicode character."""
    @staticmethod
    def encode_ordinary(s):
        return list(s.encode())

    @staticmethod
    def decode_bytes(ids):
        return bytes(ids)


class WindowTests(unittest.TestCase):
    def test_contiguous_budget_and_deduplication(self):
        text = "河浜" * 20 + "文本" * 90
        source = Fragment("first", "fetch", text)
        other = Fragment("other", "snippet", text)
        a = list(windows([source], Codec))
        self.assertGreater(len(a), 1)
        self.assertEqual(a, list(windows([source, source], Codec)))
        self.assertEqual(2 * len(a), len(list(windows([source, other], Codec))))
        for p in a:
            self.assertIn(p.text, text)
            self.assertLessEqual(p.size, LIMIT)
            self.assertEqual(p.size, len(p.text.encode()))

    def test_both_views_and_stable_ties(self):
        for sources in ("abcdef", "zyxwvu"):
            x = tuple(Window(s, t, 2) for s, t in zip(
                sources, ("Blue Bay", "Bay Sky", "Otter", "Otter Bay", "Bay", "Pine")))
            plain, mixed = select(x, "bay", "", "otter")
            self.assertEqual(plain, (x[0], x[1], x[3], x[4]))
            self.assertEqual(mixed, (x[3], x[0], x[2], x[1]))
            self.assertEqual(len(mixed), SLOTS)

    def test_no_crossing_sources_or_substrings(self):
        x = tuple(Window(str(i), t, 2) for i, t in enumerate(
            ("Red", "Bay", "Red Bayou", "Harbour", "red bay")))
        plain, mixed = select(x, "", "", "Red Bay")
        self.assertEqual(plain, x[:4])
        self.assertEqual(mixed, (x[4], *x[:3]))
        self.assertEqual(select(x, "", "Harbour", "")[0][0], x[3])

    def test_missing_and_all_matches(self):
        self.assertEqual(select((), "", "", ""), ((), ()))
        x = (Window("a", "1", 1), Window("b", "1 2", 2))
        self.assertEqual(select(x, "", "", "1"), (x, x))
        self.assertEqual(select(x, "", "", "2 3"), (x, x))

    def test_reject_other_roles(self):
        with self.assertRaises(ValueError):
            list(windows([Fragment("x", "assistant", "text")], Codec))
