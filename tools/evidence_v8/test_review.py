import json
from dataclasses import asdict, replace
from types import SimpleNamespace
import unittest

from . import review
from .context import (Card, Passage, pack, payload, bytes_used, target_query,
                      read_rank, windows, wire)
from .review import independent, parse, run, Reply
from .sampling import Item, choose
from .sieve import supplement

Q = "Who designed the pavilion that won the fair?"
QUOTE = "Luna Vale designed the copper pavilion."
D = "Mira Hill"
GAP = Reply(wire(dict(status="gap", missing="designer", query="copper pavilion designer")))
UNKNOWN = Reply('{"status":"unknown"}')
OBS = (Passage("opaque_identifier_47", "title", "Exhibitions"),
       Passage("opaque_identifier_47", "snippet", "The copper pavilion won the fair."))
EXTRA = (Passage("doc12", "title", "Design studio"), Passage("doc12", "fetch", QUOTE))
FULL = OBS + EXTRA


def answer(i=1, value="Luna Vale", quote=QUOTE):
    return Reply(wire(dict(status="answer", answer=value, id=i, quote=quote,
                           subject="copper pavilion", relation="designer")))


def support(messages):
    records = json.loads(messages[1]["content"])["excerpts"]
    return answer(next(i for i, _, s in records if QUOTE in s))


def fail(*a):
    raise AssertionError("unexpected callback")


class IndependentReview(unittest.TestCase):
    def trial(self, old, responses, draft=D, found=EXTRA, previous=()):
        self.prompts, self.searches = [], []
        remaining = iter(responses)

        def complete(messages, limit):
            self.assertEqual(limit, review.MAX_OUTPUT)
            self.prompts.append(messages)
            result = next(remaining)
            return result(messages) if callable(result) else result

        def lookup(query, k, spans):
            self.searches.append((query, k))
            self.assertEqual(tuple(old), spans)
            return found

        result = run(Q, draft, old, previous, complete, lookup)
        self.assertEqual(list(remaining), [])
        return result

    def test_blind_before_arbitration(self):
        result = self.trial(FULL, [support, support])
        self.assertEqual((result.answer, result.reason), ("Luna Vale", "replace"))
        self.assertNotIn(D, wire(self.prompts[0]))
        self.assertIn(D, wire(self.prompts[1]))
        first = self.prompts[0]
        self.trial(FULL, [support, support], draft="Other arbitrary answer")
        self.assertEqual(first, self.prompts[0])
        self.assertFalse(self.searches)

    def test_query_and_no_third_turn(self):
        out = self.trial(OBS, [GAP, support])
        self.assertTrue(out.fresh_support)
        self.assertEqual([("copper pavilion designer", 5)], self.searches)
        self.assertEqual(out.answer, "Luna Vale")
        self.assertEqual(len(self.prompts), 2)

    def test_agree_early(self):
        out = self.trial(FULL, [support], draft="LUNA VALE")
        self.assertEqual((out.reason, out.answer, out.second_bytes), ("agreement", "LUNA VALE", 0))

    def test_repeated_and_empty_results(self):
        out = self.trial(OBS, [GAP], previous=("designer AND copper[title] pavilion",))
        self.assertEqual((self.searches, out.reason), ([], "no_new_evidence"))
        out = self.trial(OBS, [GAP], found=OBS)
        self.assertEqual((out.answer, len(self.searches), out.second), (D, 1, None))

    def test_gap_can_start_without_evidence(self):
        out = self.trial((), [GAP, support])
        self.assertEqual((out.answer, out.fresh_support), ("Luna Vale", True))

    def test_unknown_disagreement_and_transport(self):
        out = self.trial(FULL, [support, UNKNOWN])
        self.assertEqual(out.answer, D)
        record = Passage("x", "fetch", "Alex Ren designed the silver pavilion.")

        def other(messages):
            i = next(i for i, _, text in json.loads(messages[1]["content"])["excerpts"]
                     if text == record.text)
            return answer(i, "Alex Ren", record.text)

        out = self.trial(FULL + (record,), [support, other])
        self.assertEqual((out.answer, out.reason), (D, "disagreement"))
        for bad in [Reply("{}", "length"), Reply("", "rejected"), Reply("not json"),
                    Reply('{"status":"gap","status":"answer"}'), Reply("null")]:
            self.assertEqual(self.trial(OBS, [bad]).answer, D)

    def test_blank_draft(self):
        with self.assertRaises(ValueError):
            run(Q, " ", (), (), fail, fail)

    def test_no_oracle_or_identifiers(self):
        cards, request = independent(Q, OBS)
        self.assertEqual(set(json.loads(request[-1]["content"])), {"question", "excerpts"})
        self.assertNotIn("opaque_identifier_47", wire(request))
        self.assertEqual(independent(Q, tuple(replace(p, source="another") for p in OBS))[1], request)
        self.assertEqual(payload(cards)[0][2], OBS[-1].text)

    def test_quote_boundaries(self):
        def check(text, value, quote=None):
            cards = [Card("id", "Title", text)]
            return parse(answer(1, value, quote or text), cards, blind=True).status
        self.assertEqual(check("The change was -10.3%.", "10"), "bad_citation")
        self.assertEqual(check("The change was -10.3%.", "-10.3%"), "answer")
        self.assertEqual(check("The fee was 12,500.", "500"), "bad_citation")
        self.assertEqual(check("The rate was 15%.", "15", "The rate was 15"), "bad_citation")
        self.assertEqual(check("A new city hall", "city", "city"), "bad_citation")
        self.assertEqual(check("Norway hosted it.", "way"), "bad_citation")
        self.assertEqual(check("He won it.", "Title"), "bad_citation")
        self.assertEqual(check(QUOTE, "Vale", "Vale won the fair."), "bad_citation")

    def test_citation_is_bound_to_card(self):
        cards = (Card("a", "", "Other text"), Card("b", "", QUOTE))
        for idx in (1, 0, True, -1, 3, "2"):
            self.assertEqual(parse(answer(idx), cards, blind=True).status, "bad_citation")
        self.assertEqual(parse(answer(2), cards, blind=True).status, "answer")


class ContextAndSearch(unittest.TestCase):
    def test_budget_and_unicode(self):
        view = tuple(Passage(str(i), "fetch", "🌍 façade 展览品 " * 100) for i in range(25))
        cards = pack("展览品", view, limit=3100)
        self.assertTrue(cards)
        self.assertLessEqual(bytes_used(cards), 3100)
        self.assertTrue(all(c.text in view[0].text for c in cards))
        self.assertEqual((), pack(Q, FULL, limit=2))
        self.assertTrue(all(len(w) <= 560 for w in windows("z"*4500)))

    def test_no_queries_or_unseen_information(self):
        spans = OBS + (Passage("other", "query", "secret"), Passage("other", "title", "bonus"))
        self.assertEqual(independent(Q, spans)[1], independent(Q, OBS)[1])
        self.assertEqual(pack(Q, OBS), pack(Q, OBS * 5))
        self.assertFalse(any(c.fresh for c in pack(Q, FULL, new=EXTRA)))

    def test_query_guard(self):
        cards = pack(Q, OBS)
        for bad in ("", "topic", "unrelated words", "pavilion "*25, "OR AND NOT"):
            self.assertEqual(target_query(bad, Q, cards, ()), "")
        self.assertEqual(target_query("fair AND pavilion?*", Q, cards, ()), "fair pavilion")
        self.assertEqual(target_query("pavilion fair", Q, cards, ("fair[title] AND pavilion",)), "")

    def test_no_duplicate_read(self):
        listing = (Passage("p", "title", "Pavilion designer"), Passage("q", "title", "Designer"))
        self.assertEqual(read_rank("pavilion designer", listing, ()), 1)
        self.assertEqual(read_rank("pavilion designer", listing, [Passage("p", "fetch", "x")]), 2)
        self.assertEqual(read_rank("unrelated topic", listing, ()), 0)

    def test_rank_binding(self):
        state = SimpleNamespace(last_hits=[])
        log = []

        class Workspace:
            def __getitem__(self, name):
                return SimpleNamespace(state=state, ranking="bm25")

            def run(self, name, args):
                if name == "search_s":
                    state.last_hits = ["unparsed", "p"]
                return "listing"

        def fragments(name, observation):
            if name == "search_s":
                yield SimpleNamespace(doc="p", kind="title", text="Pavilion Designer")
            else:
                yield SimpleNamespace(doc="p", kind="fetch", text=QUOTE)

        result = supplement(Workspace(), "pavilion designer", 5, (), fragments, lambda *v: log.append(v))
        self.assertEqual(log[1][1], {"rank": 2, "section": "body"})
        self.assertEqual(result[-1].text, QUOTE)
        self.assertEqual(len(log), 2)

    def test_independent_sample(self):
        items = [Item(str(i), "topic " + str(i), tuple(str(i*10+j) for j in range(2+i%3)))
                 for i in range(18)]
        items.append(Item("trap", "TOPIC: 0!!", ("alias1", "alias2")))
        items.append(Item("leak", "different", ("10", "alias3")))
        result, info = choose(items, {"0"}, {"1"}, {"2"}, size=3)
        self.assertEqual((len(result), info["atoms"], info["shared_atoms"]), (9, 27, 0))
        self.assertFalse(set(result) & {"0", "1", "2", "trap", "leak"})
        self.assertEqual(result, choose(list(reversed(items)), {"0"}, {"1"}, {"2"}, size=3)[0])


if __name__ == "__main__":
    unittest.main()
