"""Invented examples only. Never load experimental questions or labels."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from . import review
from .context import (Passage, Card, compact, pack, payload, bytes_used, target_query,
                      read_rank, windows, wire)
from .gate import append_only, consider
from .proof import Finding, Link, parse
from .review import independent, run, Reply
from .sampling import Item, choose
from .sieve import supplement

Q = "Who designed the pavilion that won the fair?"
D = "Mira Hill"
QUOTE = "Luna Vale designed the copper pavilion."
OBS = (Passage("p", "title", "Exhibitions"),
       Passage("p", "snippet", "The copper pavilion won the fair."))
EXTRA = (Passage("d", "title", "Studio"), Passage("d", "fetch", QUOTE))
FULL = OBS + EXTRA
OPEN = Reply('{"status":"open"}')
LINK = dict(id=1, value="copper pavilion", quote=OBS[1].text)
GAP = dict(status="gap", premises=[LINK], anchor="copper pavilion",
           query="copper pavilion designer", missing="name of designer")
SOLVED = dict(status="answer", subject="copper pavilion", relation="designer",
              answer="Luna Vale", premises=[LINK], id=2, quote=QUOTE)
CARDS = (Card("p", "Exhibitions", OBS[1].text), Card("d", "Studio", QUOTE))


def reply(data):
    return Reply(wire(data))


def checked(data, cards=CARDS, question=Q):
    return parse(reply(data), cards, question, initial=True)


def solution(request):
    mapping = {s: i for i, title, s in json.loads(request[1]["content"])["excerpts"]}
    return reply(dict(SOLVED, id=mapping[QUOTE], premises=[dict(LINK, id=mapping[OBS[1].text])]))


class Proof(unittest.TestCase):
    def test_complete_chain_and_direct_question(self):
        self.assertEqual(checked(SOLVED).status, "answer")
        result = checked(dict(SOLVED, premises=[]), question="Who designed the copper pavilion?")
        self.assertEqual(result.status, "answer")

    def test_missing_and_circular_evidence(self):
        result = checked(dict(SOLVED, premises=[]))
        self.assertEqual(result.reason, "unproven_subject")
        copied = dict(LINK, id=2, quote=QUOTE)
        self.assertEqual(checked(dict(SOLVED, premises=[copied])).reason, "unproven_subject")
        unrelated = dict(LINK, quote="The copper pavilion has moved.")
        self.assertEqual(checked(dict(SOLVED, premises=[unrelated])).reason, "premise_citation")

    def test_requires_subject_in_last_source(self):
        other = "Luna Vale designed another building."
        fake = [CARDS[0], replace(CARDS[1], text=other)]
        self.assertEqual(checked(dict(SOLVED, quote=other), fake).reason, "subject_not_in_source")

    def test_unrelated_premise(self):
        record = dict(LINK, quote="A copper pavilion exists.")
        cards = [Card("x", "", record["quote"]), CARDS[1]]
        out = checked(dict(SOLVED, premises=[record]), cards, "Who produced the award winner?")
        self.assertEqual(out.reason, "unlinked_premise")

    def test_wrong_ids_and_injected_text(self):
        for i in (True, "2", 1, -2, 0, 9):
            self.assertEqual(checked(dict(SOLVED, id=i)).reason, "final_citation")
        self.assertEqual(checked(dict(SOLVED, quote="Luna Vale led an exhibition.")).status, "invalid")
        self.assertEqual(checked(dict(SOLVED, quote="Luna Vale")).status, "invalid")
        self.assertEqual(checked(dict(SOLVED, answer="Vale", quote="Vale")).status, "invalid")

    def test_numerical_values(self):
        for value in ("10", "10.3", "3", "10.3%"):
            quote = "The rate was -10.3%."
            outcome = checked(dict(SOLVED, answer=value, quote=quote),
                              [CARDS[0], Card("f", "copper pavilion", quote)])
            self.assertEqual(outcome.reason, "final_citation")
        self.assertEqual(checked(dict(SOLVED, answer="-10.3%", quote=quote),
                         [CARDS[0], Card("f", "copper pavilion", quote)]).status, "answer")

    def test_invalid_output(self):
        for msg in (Reply("null"), Reply('{"status":"answer","status":"open"}'),
                    Reply("not json"), Reply("", "rejected"), Reply("{}", "length")):
            self.assertEqual(parse(msg, CARDS, Q, initial=True).status, "invalid")
        self.assertEqual(parse(reply(GAP), CARDS, Q, initial=False).status, "invalid")


class Admission(unittest.TestCase):
    def gate(self, data=GAP, cards=CARDS[:1], history=(), spans=OBS):
        return consider(Q, checked(data, cards), cards, history, spans, review.EXTRA_BYTES)

    def test_specific_gap_and_anchor(self):
        self.assertEqual(self.gate().reason, "search")
        self.assertEqual(self.gate(dict(GAP, anchor="missing bridge")).reason, "unproven_anchor")
        self.assertEqual(self.gate(dict(GAP, premises=[], anchor="fair")).reason, "no_confirmed_link")
        self.assertEqual(self.gate(dict(GAP, query="pavilion artist")).reason, "unfocused")
        self.assertEqual(self.gate(dict(GAP, query="copper pavilion")).reason, "unfocused")
        self.assertEqual(self.gate(dict(status="open")).reason, "not_one_gap")

    def test_covering_query(self):
        history = ("pavilion AND European designer copper[title]",)
        self.assertEqual(self.gate(history=history).reason, "covered_query")
        self.assertEqual(self.gate(history=("fair copper pavilion",)).reason, "search")

    def test_recover_before_lookup(self):
        known = Passage("d", "fetch", "Luna Vale was the copper pavilion designer.")
        found = self.gate(spans=OBS+(known,))
        self.assertEqual(found.reason, "restored")
        self.assertEqual(found.recovered[0].text, known.text)
        self.assertEqual(self.gate(cards=(*CARDS[:1], *found.recovered)).reason, "already_visible")

    def test_preservation_is_exact_even_with_excess_evidence(self):
        new = tuple(Passage(str(n), "fetch", "Copper pavilion designer wrote " + str(n) + " notes. "*90)
                    for n in range(10))
        first = CARDS[:1]
        added = append_only(Q, first, checked(GAP), new, review.EXTRA_BYTES)
        self.assertGreater(len(added), 1)
        self.assertEqual(payload(added)[:1], payload(first))
        self.assertLessEqual(bytes_used(added), bytes_used(first)+review.EXTRA_BYTES)
        self.assertEqual(append_only(Q, first, checked(GAP), new, 0), first)


class Workflow(unittest.TestCase):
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

    def test_search_and_change(self):
        out = self.trial(OBS, [reply(GAP), solution])
        self.assertEqual((out.reason, out.answer, out.fresh_support), ("replace", "Luna Vale", True))
        self.assertEqual(self.searches, [(GAP["query"], 5)])
        self.assertNotIn(D, wire(self.prompts[0]))
        self.assertIn(D, wire(self.prompts[1]))
        before, after = [json.loads(p[1]["content"])["excerpts"] for p in self.prompts]
        self.assertEqual(before, after[:len(before)])
        self.assertEqual((out.protected, out.added), (1, 1))

    def test_open_and_no_gain(self):
        self.assertEqual(self.trial(OBS, [OPEN]).answer, D)
        self.assertFalse(self.searches)
        self.assertEqual(self.trial(OBS, [reply(GAP)], found=OBS).reason, "no_gain")
        self.assertEqual(self.trial(OBS, [reply(GAP), OPEN]).reason, "second_unresolved")

    def test_agreement_or_valid_disagreement(self):
        yes = self.trial(FULL, [solution], draft="LUNA VALE")
        self.assertEqual(yes.reason, "agreement")
        request = self.prompts[0]
        changed = self.trial(FULL, [solution, solution])
        self.assertEqual(request, self.prompts[0])
        self.assertEqual(changed.answer, "Luna Vale")
        self.assertFalse(changed.query)
        self.assertFalse(self.searches)

    def test_refusal_and_unproven_subject_keep_draft(self):
        result = self.trial(OBS, [reply(GAP), reply(dict(SOLVED, premises=[]))])
        self.assertEqual((result.reason, result.answer), ("second_unproven_subject", D))
        result = self.trial(OBS, [reply(GAP), Reply("", "rejected")])
        self.assertEqual((result.reason, result.answer), ("second_rejected", D))
        with self.assertRaises(ValueError):
            self.trial(OBS, [], draft=" ")

    def test_identity_blind(self):
        first = independent(Q, OBS)[1]
        changed_ids = tuple(replace(s, source="anonymous") for s in OBS)
        self.assertEqual(first, independent(Q, changed_ids)[1])
        self.assertEqual(set(json.loads(first[1]["content"])), {"question", "excerpts", "pass"})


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
