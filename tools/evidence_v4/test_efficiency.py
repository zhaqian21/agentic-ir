"""Fast, corpus- and model-free checks for the two independent V4 operations."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from tools.evidence_v4.compact import Turn, Window, split_cards, wrap
from tools.evidence_v4.ranking import RankingCache


def card(rank=1, doc="alpha", title="Clear Water", text="Blue mountain " * 18, flag=" "):
    return f"  {rank}{flag} {doc}  {title!r}  §[Names·Life]  ib[Start·End]  matched: title  » {text}"


def result(*rows, query="Water", tag="s", hits=None):
    return Turn("search_" + tag, "\n".join([f"search: {query}  ->  x   (matches):", *rows]), hits)


def messages(*turns):
    out = [dict(role="system", content="Rules"), dict(role="user", content="Question")]
    history = []
    for turn in turns:
        history.append(SimpleNamespace(name=turn.name, raw_output="call", observation=turn.text,
                                       hit_ids=turn.hits))
        out.extend([dict(role="assistant", content="call"), dict(role="user", content=wrap(turn.text))])
    return out, history


class WindowChecks(unittest.TestCase):
    def setUp(self):
        self.w = Window(len)
        self.a = result(card())
        self.b = result(card(doc="beta"))

    def test_mixed_listing_keeps_new_text_and_current_rank(self):
        new = result(card(doc="beta"), card(rank=2), hits=("beta", "alpha"), query="Green")
        first, second = self.w.render([self.a, new])
        self.assertEqual(self.a.text, first.text)
        self.assertEqual(second.cards, 1)
        self.assertIn("search: Green", second.text)
        self.assertIn(card(doc="beta"), second.text)
        self.assertIn("  2  alpha  'Clear Water'  [same card as tool result 1, rank 1]", second.text)
        self.assertEqual(second.saved, len(new.text) - len(second.text))

    def test_any_evidence_change_survives(self):
        for other in [card(text="New entity"), card(title="Clear Water (2015)"),
                      card(flag="~"), card(doc="beta"), card().replace("Life", "Work"),
                      card().replace("title", "body"), card().replace("End", "Finish"),
                      card().replace("mountain", "Mountain")]:
            turn = result(other)
            self.assertEqual(self.w.render([self.a, turn])[-1].text, turn.text)

    def test_identical_wrapped_metadata_and_quotes(self):
        for title in ['River "Blue"', "A's river", "A's \"River\""]:
            row = card(title=title, flag="~").replace("·End", "\n·End")
            turn = result(row)
            self.assertEqual(len(split_cards(turn)), 1)
            repeated = self.w.render([turn, turn])[-1]
            self.assertIn(f"  1~ alpha  {title!r}", repeated.text)
            self.assertEqual(repeated.cards, 1)

    def test_original_survives_rollover_and_retry(self):
        before = self.w.render([self.a, self.b, self.a])
        self.assertEqual(before[2].cards, 1)
        visible = self.w.render([self.b, self.a])
        self.assertEqual(visible[1].text, self.a.text)
        after = self.w.render([self.b, self.a, self.a])
        self.assertEqual(after[:2], visible)
        self.assertIn("tool result 2", after[-1].text)
        self.assertEqual(self.w.render([self.a])[0].text, self.a.text)

    def test_no_chains_and_append_stable(self):
        prefix = self.w.render([self.a, self.a])
        extra = self.w.render([self.a, self.a, self.b, self.a])
        self.assertEqual(prefix, extra[:2])
        self.assertIn("tool result 1", extra[-1].text)

    def test_ambiguous_rows_and_errors_pass_through(self):
        choices = [result(card(rank=2)), result(card(), card(rank=2)),
                   result(card(), hits=("wrong",)), result(card(), hits=()),
                   result(card(), "  2  bad"), result(card(), "  2  fake  'no fields'"),
                   result(card(text="ERROR: failed")), result(card(text="(truncated)")),
                   result(card(text="</tool_response>")), Turn("unknown", self.a.text),
                   Turn("search_s", "search: (0 matches)"), Turn("search_s", "BQL invalid")]
        for item in choices:
            self.assertEqual(self.w.render([item, item])[-1].text, item.text)

    def test_fetch_requires_equal_resolved_text_and_one_part(self):
        passage = "fetch:\n  [doc §Lead]  " + "The story of the lake. " * 10
        read = Turn("fetch_s", passage)
        repeated = self.w.render([read, self.a, read])[-1]
        self.assertEqual(repeated.reads, 1)
        self.assertIn("[doc §Lead]", repeated.text)
        self.assertIn("tool result 1", repeated.text)
        for body in [passage + " Yes", passage.replace("Lead", "Place"), passage.replace("doc", "d2")]:
            self.assertEqual(self.w.render([read, Turn("fetch_s", body)])[-1].text, body)
        for suffix in ["\n  [doc §Life]  More", " ...(truncated)", "ERROR: missing", "<tool_response>"]:
            other = Turn("fetch_s", passage + suffix)
            self.assertEqual(self.w.render([other, other])[-1].saved, 0)

    def test_skip_expensive_or_equal_replacements(self):
        for measure in [lambda x: 1, lambda x: 1 if "same card" not in x else 2]:
            self.assertEqual(Window(measure).render([self.a, self.a])[-1].text, self.a.text)

    def test_no_side_effects_or_dangling_reference_in_actual_suffix(self):
        source, history = messages(self.a, self.b, self.a)
        before = deepcopy((source, history))
        changed = self.w.messages(source, history)
        self.assertNotEqual(changed[-1], source[-1])
        self.assertEqual(changed[:-1], source[:-1])
        self.assertEqual((source, history), before)
        shorter = source[:2] + source[-4:]
        self.assertEqual(self.w.messages(shorter, history), shorter)
        self.assertEqual(self.w.messages(source, history), changed)

    def test_unexpected_message_layout_never_rewritten(self):
        for key, value in [("content", "short"), ("role", "tool"), ("name", "custom")]:
            source, history = messages(self.a, self.a)
            source[-1][key] = value
            self.assertEqual(self.w.messages(source, history), source)
        self.assertEqual(self.w.messages([], []), [])

    def test_tool_variants_are_isolated(self):
        for tag in ("s", "bqldos", "bqlds"):
            x = result(card(), tag=tag)
            self.assertEqual(Window(len, tag).render([x, x])[-1].cards, 1)
        self.assertEqual(Window(len, "bqlds").render([self.a, self.a])[-1].cards, 0)
        with self.assertRaises(ValueError):
            Window(len, "unrecognized")


class Fake:
    def __init__(self):
        self.calls = []

    def run_with_count(self, expr, k):
        self.calls.append((expr, k))
        if expr == "fail":
            raise RuntimeError("temporary")
        return ([] if expr == "zero" else [("item", 1.0)]), int(expr != "zero")

    def soft_topk(self, terms, k):
        self.calls.append((tuple(terms), k))
        return [("other", 2.0)]


class RankingChecks(unittest.TestCase):
    def setUp(self):
        self.raw = Fake()
        self.cache = RankingCache(self.raw)

    def test_distinct_expression_k_and_fresh_lists(self):
        self.cache.run_with_count("term", 3)[0].clear()
        self.assertEqual(self.cache.run_with_count("term", 3), ([("item", 1.0)], 1))
        self.cache.run_with_count("term", 4)
        self.cache.run_with_count("Term", 3)
        self.assertEqual(len(self.raw.calls), 3)
        self.assertEqual(self.cache.stats()["exact_hits"], 1)

    def test_fallback_order_k_and_multiplicity(self):
        self.cache.soft_topk(["a", "b"]).clear()
        self.assertTrue(self.cache.soft_topk(["a", "b"]))
        for terms in [["a", "b", "b"], ["b", "a"], ["a"]]:
            self.cache.soft_topk(terms)
        self.cache.soft_topk(["a", "b"], k=9)
        self.assertEqual(len(self.raw.calls), 5)
        self.assertEqual(self.cache.stats()["soft_hits"], 1)

    def test_negative_hits_and_exceptions(self):
        for _ in range(2):
            self.assertEqual(self.cache.run_with_count("zero"), ([], 0))
            with self.assertRaises(RuntimeError):
                self.cache.run_with_count("fail")
        self.assertEqual(self.raw.calls, [("zero", 100), ("fail", 100), ("fail", 100)])

    def test_episodes_do_not_share(self):
        self.cache.run_with_count("term")
        RankingCache(self.raw).run_with_count("term")
        self.assertEqual(len(self.raw.calls), 2)
        with self.assertRaises(ValueError):
            RankingCache(SimpleNamespace(dense=object()))

    def test_cache_eviction(self):
        for i in range(129):
            self.cache.run_with_count(str(i))
        self.cache.run_with_count("0")
        self.assertEqual(len(self.raw.calls), 130)
