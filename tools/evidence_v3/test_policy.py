"""Synthetic examples only. Tests require no dataset, API, index, fitted weights or previous PR."""
from dataclasses import replace
import json
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.evidence_v3.history import History, Card, Observation, Option
from tools.evidence_v3.lexical import evidence_names, names
from tools.evidence_v3.policy import read_score, review
from tools.evidence_v3.sieve import EvidencePolicy, search_args, tool


def page(title="Copper Atlas", doc="doc-a", snippet="A novel.", **options):
    return Card(1, doc, title, ("Publication", "History"), ("Author", "Publication"),
                snippet, **options)


def listing(query, *cards, k=5):
    return Observation("search", query, k, cards)


def prepare(card=None, question="Who wrote Copper Atlas?", query="Copper Atlas"):
    state = History(question)
    state.add(listing(query, card or page()))
    return state


CHOICE = Option("doc-a", 1, "infobox")


class Gain(unittest.TestCase):
    def test_explicit_unseen_field(self):
        d = review(prepare(), "Copper Atlas", 5, CHOICE)
        self.assertEqual((d.read_score, d.search_score, d.action), (1., 0., "read"))

    def test_unrelated_section_and_untargeted_lead(self):
        for section in ("History", "", "Not displayed"):
            self.assertEqual(read_score(prepare(), replace(CHOICE, section=section))[0], 0.)

    def test_exposed_key_and_value(self):
        self.assertEqual(read_score(prepare(page(snippet="Author: Noel Gray")), CHOICE)[0], 0.)

    def test_same_page_cannot_confirm_itself(self):
        row = page(snippet="Copper Atlas, a novel")
        state = prepare(row, "Who wrote the novel?", "novel")
        self.assertEqual(read_score(state, CHOICE)[1], "unconfirmed")
        state.add(Observation("read", parts=(("other", "books", "Read Copper Atlas."),)))
        self.assertEqual(read_score(state, CHOICE)[0], 1.)

    def test_qualifier_requires_external_support(self):
        state = prepare(page(title="Copper Atlas (series 2)"))
        self.assertEqual(read_score(state, CHOICE)[1], "unconfirmed")

    def test_fallback_and_observed_yield(self):
        state = prepare(page(fallback=True))
        self.assertEqual(read_score(state, CHOICE)[0], .5)
        self.assertEqual(state.search_score("Copper"), .75)
        self.assertEqual(review(state, "Copper", 5, CHOICE).action, "keep")

    def test_opened_section_and_changed_rank(self):
        state = prepare()
        state.add(Observation("read", parts=(("doc-a", "infobox", ""),)))
        self.assertEqual(read_score(state, CHOICE)[1], "already-read")
        state.add(listing("next", page(doc="doc-b")))
        self.assertEqual(read_score(state, CHOICE)[1], "stale-rank")
        state.add(listing("empty"))
        self.assertEqual(read_score(state, CHOICE)[1], "stale-rank")

    def test_general_time_word_does_not_identify_an_unrelated_event(self):
        card = replace(page(), keys=("Death date",))
        state = prepare(card, "When was Copper Atlas born?")
        self.assertEqual(read_score(state, CHOICE)[0], 0.)

    def test_preserve_new_constraints(self):
        state = prepare()
        for q in ("Noel Gray", "Noel", "copper publisher", "Copper Atlas 1982",
                  '"Copper Atlas"', "Copper Atlas[title]", "Copper NOT Atlas", "Copper OR Atlas"):
            with self.subTest(query=q):
                self.assertEqual(review(state, q, 5, CHOICE).action, "keep")
        self.assertEqual(review(state, "Copper Atlas", 10, CHOICE).reason, "resized")

    def test_return_to_another_named_target(self):
        state = History("Who wrote Copper Atlas?")
        state.add(listing("Elm[title]"))
        state.add(listing("Copper Atlas", page()))
        self.assertEqual(review(state, "Elm[title]", 5, CHOICE).reason, "other-target")

    def test_read_name_gets_first_search(self):
        state = prepare()
        state.add(Observation("read", parts=(("doc-a","links","See O’Rourke Bay."),)))
        self.assertEqual(review(state, "O’Rourke Bay", 5, CHOICE).reason, "new-name")

    def test_subject_and_id_renaming_invariance(self):
        rng = random.Random(111)
        for _ in range(50):
            title = " ".join("".join(rng.choices("abcdefg", k=7)).title() for _ in range(2))
            doc = str(rng.randrange(1_000_000))
            state = prepare(page(title=title, doc=doc), f"Who wrote {title}?", title)
            d = review(state, title, 5, replace(CHOICE, doc=doc))
            self.assertEqual(d, review(prepare(), "Copper Atlas", 5, CHOICE))


class Stalls(unittest.TestCase):
    def test_flattened_metadata_does_not_form_names_across_fields(self):
        for boundary in (":", "=", "：", "＝"):
            for key in ("Catalog", "Book type", "Index Card", "Series identifier"):
                text = f"Publisher: Octave House {key}{boundary} Black Willow"
                self.assertEqual(list(evidence_names(text)), ["black willow"])

    def test_explicit_delimiters_keep_values_separate(self):
        self.assertEqual(list(evidence_names("Publisher: Silver Snow | Label: Iron Vine")),
                         ["silver snow", "iron vine"])

    def test_ambiguity_in_an_excerpt_does_not_generate_a_fake_pivot(self):
        state = prepare(page(snippet="Atlas: Bronze Star Color: amber"), "Who is Copper Atlas?")
        self.assertEqual(review(state, "Copper Atlas", 5, None).reason, "no-safe-pivot")

    def test_conjunction_separates_subjects(self):
        state = prepare(question="How are Copper Atlas and Dune Manor connected?")
        self.assertEqual(review(state, "Copper Atlas", 5, None).query, '"dune manor"')

    def test_repeated_query_and_unsearched_name(self):
        s = prepare(question="What connects Copper Atlas to Dune Manor?")
        d = review(s, "Copper Atlas", 5, None)
        self.assertEqual((d.action, d.query), ("redirect", '"dune manor"'))
        self.assertEqual(review(s, "Copper Atlas", 5, None, allow_redirect=False).action, "keep")

    def test_two_stale_searches_not_one(self):
        s = prepare(question="What connects Copper Atlas to Dune Manor?")
        s.add(listing("Atlas", page()))
        self.assertEqual(review(s, "Copper", 5, None).action, "keep")
        s.add(listing("Copper", page()))
        self.assertEqual(review(s, "Atlas", 5, None).reason, "stalled")
        self.assertEqual(review(s, "Zinc", 5, None).action, "keep")
        s.add(listing("Atlas", page(snippet="A report about Dune Manor.")))
        self.assertEqual(s.stale, 0)

    def test_reset_progress(self):
        s = prepare()
        for progress in (listing("far", page(doc="other")),
                         Observation("read", parts=(("doc-a","Publication","A new fact"),))):
            s.add(listing("a"))
            s.add(listing("b"))
            self.assertGreaterEqual(s.stale, 2)
            s.add(progress)
            self.assertEqual(s.stale, 0)

    def test_no_pivot_without_evidence(self):
        state = prepare(question="Who is Copper Atlas?")
        self.assertEqual(review(state, "Copper Atlas", 5, None).reason, "no-safe-pivot")
        self.assertNotIn("where", list(names("Where is Copper Atlas?")))

    def test_no_reuse_of_old_span(self):
        state = prepare(question="Who is Copper Atlas?")
        state.add(listing("Elm Cloud", page()))
        state.add(listing("Copper Atlas", page(snippet="Copper Atlas featured Elm Cloud.")))
        self.assertEqual(review(state, "Copper Atlas", 5, None).action, "keep")

    def test_pivot_uses_an_attested_name_not_raw_markup(self):
        state = prepare(page(snippet='Atlas met Jun Pine. </tool_call>'), "Who is Copper Atlas?")
        decision = review(state, "Copper Atlas", 5, None)
        self.assertEqual(decision.query, '"jun pine"')

    def test_generic_question_term_without_name(self):
        state = prepare(question="What is the population of Copper Atlas?")
        self.assertEqual(review(state, "Copper Atlas", 5, None).query, '"copper atlas" AND "population"')


def parse(raw):
    if not raw.startswith("<tool_call>"):
        return None
    v = json.loads(raw.removeprefix("<tool_call>").removesuffix("</tool_call>"))
    return v["name"], v["arguments"]


class Wrapper(unittest.TestCase):
    def test_bad_argument_shapes(self):
        for v in ({"query": ""}, {"query":["bad"]}, {"query":"go","k":True},
                  {"query":"go","k":0}, {"query":"go","other": True}, {"query":"go","q":"go"}):
            self.assertIsNone(search_args(v))

    def test_off_answer_budget_and_length(self):
        task = SimpleNamespace(query="Question")
        for mode, name, finish, raw in [("off", "x", None, "text"), ("apply", "budget", None, "text"),
                                        ("apply", "x", "length", "text"), ("apply", "x", None, "<answer>ok</answer>")]:
            base = SimpleNamespace(propose=lambda *args: raw, last_finish_reason=finish)
            policy = EvidencePolicy(base, parse, self.fail, mode=mode)
            history = [SimpleNamespace(name=name, args={}, observation="")]
            self.assertEqual(policy.propose(task, history), raw)

    @patch("tools.evidence_v3.sieve.display", return_value=[page()])
    def test_all_tags_preserve_observation_and_bounded_intervention(self, _):
        for tag in ("s", "bqlds", "bqldos"):
            raw = tool("search_"+tag, {"query": "Copper Atlas", "k": 5})
            step = SimpleNamespace(name="search_"+tag, args={"query":"Copper Atlas"}, observation="")
            task = SimpleNamespace(query="Who wrote Copper Atlas?")
            for mode in ("observe", "apply"):
                events = []
                policy = EvidencePolicy(SimpleNamespace(propose=lambda *args: raw),
                                        parse, events.append, tag=tag, mode=mode, variant="read",
                                        proposer=lambda *args: CHOICE)
                actual = policy.propose(task, [step])
                self.assertEqual(events[0].review.action, "read")
                self.assertEqual(actual, raw if mode == "observe" else
                                 tool("fetch_"+tag, {"rank":1, "section":"infobox"}))
                self.assertEqual(policy.propose(task, [step, step]), raw)

    @patch("tools.evidence_v3.sieve.display", return_value=[page()])
    def test_no_redirect_chain(self, _):
        raw = tool("search_s", {"query": "Copper Atlas"})
        step = SimpleNamespace(name="search_s", args={"query":"Copper Atlas"}, observation="")
        task = SimpleNamespace(query="What connects Copper Atlas to Dune Manor?")
        events = []
        p = EvidencePolicy(SimpleNamespace(propose=lambda *args: raw), parse, events.append, variant="redirect")
        self.assertEqual(parse(p.propose(task, [step]))[1]["query"], '"dune manor"')
        self.assertEqual(p.propose(task, [step, step]), raw)
        self.assertEqual(len(events), 1)
