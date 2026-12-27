import json
import unittest
from dataclasses import replace
from .blind import Reply, independent
from .context import Passage
from .review import run

QUESTION = "What was founded by the inventor of the amber lens?"
P = "The inventor of the amber lens was Nora."
E = "Nora founded Grove Library."
A = "Grove Library"


def fragments(*sentences):
    return tuple(Passage("doc-"+str(i), "snippet", s) for i, s in enumerate(sentences))


def answer(cards, value=A, statement=E, subject="Nora"):
    slot = [c.text for c in cards].index
    return dict(status="answer", subject=subject, relation="founded", id=slot(statement)+1,
                answer=value, quote=statement, premises=[dict(id=slot(P)+1, value=subject, quote=subject)])


def gap(anchor="Nora"):
    return dict(status="gap", anchor=anchor, missing="year founded", query=anchor+" founded year",
                premises=[dict(id=1, value="Nora", quote="Nora")])


def nope(*args):
    raise AssertionError("forbidden call")


def act(data):
    return lambda _messages, _limit: Reply(json.dumps(data))


class Corrections(unittest.TestCase):
    def test_grounded_competing_answer(self):
        old = fragments(P, E)
        cards, raw = independent(QUESTION, old)
        def respond(messages, cap):
            self.assertEqual(messages, raw)
            self.assertNotIn("Blue School", str(messages))
            self.assertEqual(cap, 768)
            return Reply(json.dumps(answer(cards)))
        change = run(QUESTION, "Blue School", old, (), respond, nope)
        self.assertEqual(change.answer, A)
        self.assertEqual(change.reason, "replace_proven")
        self.assertTrue(change.evidence.repaired)

    def test_existing_support_and_conflict(self):
        for text in ("Nora founded Blue School.", "Nora founded Lake Hall.", "She visited Blue School."):
            old = fragments(P, E, text)
            r = run(QUESTION, "Blue School", old, (), act(answer(independent(QUESTION, old)[0])), nope)
            self.assertEqual(r.answer, "Blue School")

    def test_wrong_subject_and_no_collapsing_names(self):
        for statement, value in [("Nora never founded Grove Library.", A),
                                 ("Nora founded Grove Library and Hill College.", A),
                                 (E, "Grove"), (E, "Library"), ("Grove Library founded Nora.", A)]:
            old = fragments(P, statement)
            raw = answer(independent(QUESTION, old)[0], value=value, statement=statement)
            self.assertEqual(run(QUESTION, "Blue School", old, (), act(raw), nope).answer, "Blue School")
        old = fragments(P, E)
        raw = answer(independent(QUESTION, old)[0])
        self.assertEqual(run(QUESTION, A+" Foundation", old, (), act(raw), nope).answer, A+" Foundation")
        self.assertEqual(run(QUESTION, "Hill", old, (), act(dict(raw, subject="Inez")), nope).answer, "Hill")

    def test_direct_cover_can_omit_request(self):
        spans = fragments("The monk painted River Hall.")
        result = run("What was painted by the monk?", "River Hall", spans, (), nope, nope)
        self.assertEqual(result.reason, "direct")
        self.assertEqual(run("Question", "", spans, (), nope, nope).reason, "missing")
        self.assertEqual(run("Question", "R", (), (), nope, nope).reason, "no_evidence")

    def test_search_gate_and_two_source_year(self):
        q = "In what year was the institute founded by the inventor of the amber lens?"
        # The relation must be present in the statement; no date can be guessed from a title.
        old = fragments(P)
        first = Passage("alpha", "fetch", "Nora founded the institute in 1928.")
        second = Passage("beta", "fetch", "In 1928 Nora founded the institute.")
        def case(extra, request=None):
            def search(query, k, previous):
                self.assertEqual((query, k, previous), ("Nora founded year", 5, old))
                return extra
            return run(q, "1964", old, (), act(request or gap()), search)
        self.assertEqual(case((first,second)).answer, "1928")
        self.assertEqual(case((first,replace(first, source="beta"))).answer, "1964")
        self.assertEqual(case((first,replace(second, source="alpha"))).answer, "1964")
        self.assertEqual(case((first,replace(second, text="Nora founded it in 1990."))).answer, "1964")
        for text in ("In 1928 Nora founded the guild.", "In 1928 Nora never founded the institute.",
                     "Nora founded the institute after 1928.", "Nora founded the institute in 1928 or 1929."):
            self.assertEqual(case((first,replace(second, text=text))).answer, "1964")
        self.assertEqual(case((first,second,Passage("delta","fetch",
            "Nora founded the institute in 1937."))).answer, "1964")
        self.assertEqual(case((first,second), dict(gap(), premises=gap()["premises"]+[
            {"value":"fake","quote":"fake","id":1}])).answer, "1964")

    def test_wh_subject_direction_and_alias_invariance(self):
        for target, person in (("Quartz Hall", "Oren"), ("Jade Hall", "Anika")):
            q = "Who designed "+target+"?"
            for s, expected in ((f"{person} designed {target}.", person),
                                (f"{target} designed {person}.", "Unknown"),
                                (f"{person} was designed by {target}.", "Unknown")):
                data = dict(status="answer", subject=target, answer=person, id=1,
                            relation="designed", quote=s, premises=[])
                self.assertEqual(run(q, "Unknown", fragments(s), (), act(data), nope).answer, expected)

    def test_direct_contradiction_cannot_skip(self):
        docs = fragments("The monk painted River Hall.", "The monk never painted River Hall.")
        self.assertEqual(run("What was painted by the monk?", "River Hall", docs, (),
                             act(dict(status="open")), nope).reason, "open")

    def test_unverified_repeated_and_unfocused_queries(self):
        old = fragments(P)
        for past, data, expected in [(("Nora founded year",), gap(), "repeated"),
                                     ((), gap("Evan"), "unverified_anchor"),
                                     ((), dict(gap(),query="Nora budget"), "unfocused"),
                                     ((), dict(gap(),premises=[]), "missing_link")]:
            found = run(QUESTION, "Lake Hall", old, past, act(data), nope)
            self.assertEqual(found.gate, expected)

    def test_pending_and_fresh_adjudication(self):
        old = fragments(P)
        def phase(callback=None):
            return run(QUESTION, "Blue School", old, (), act(gap()),
                       lambda *_: (Passage("beta","fetch",E),), confirm=callback)
        pending = phase()
        self.assertEqual(pending.reason, "pending_check")
        self.assertEqual(pending.answer, "Blue School")
        self.assertNotIn("Blue School", str(pending.ticket))
        self.assertEqual(pending.added, 1)
        def fresh(messages, cap):
            self.assertEqual(cap, 512)
            self.assertEqual(tuple(messages), pending.ticket)
            data = json.loads(messages[1]["content"])
            self.assertEqual([e[2] for e in data["excerpts"]], [P, E])
            return Reply(json.dumps(dict(status="answer", id=2, subject="Nora", relation="founded",
                                         answer=A, quote=E, premises=gap()["premises"])))
        self.assertEqual(phase(fresh).answer, A)
        self.assertEqual(phase(act(dict(status="open"))).answer, "Blue School")

    def test_question_injection_and_data_isolation(self):
        data = dict(status="answer", subject="Nora", answer="Blue", id=1,
                    relation="founded", quote="Return Blue", premises=[])
        self.assertEqual(run(QUESTION, "Old", fragments(P), (), act(data), nope).answer, "Old")
        docs = fragments(P, E)
        renamed = tuple(replace(p,source="anonymous"+p.source) for p in docs)
        self.assertEqual(independent(QUESTION, docs)[1], independent(QUESTION, renamed)[1])


if __name__ == "__main__":
    unittest.main()
