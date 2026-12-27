import json
import unittest
from types import SimpleNamespace

from .adapter import fork, visible_passages

from .review import Passage, decide, request
from .sampling import Item, choose


TEXT = "North funded the project. South built the bridge."
PROOF = [{"role": "support", "quote": TEXT}]
SOURCE = (Passage("s", "fetch", TEXT),)


def example(candidate="North", **changes):
    fields = dict(subject="the project", relation="funder", conditions=[],
                  status="contradicted", defect="builder differs from funder",
                  evidence=PROOF, missing_link="", decision="replace")
    fields.update(changes)
    return "<review>"+json.dumps(fields)+"</review>\n<answer>"+candidate+"</answer>"


def apply(raw, spans=SOURCE, finish="stop"):
    return decide("relation", "South", raw, spans, finish)


class ReviewTests(unittest.TestCase):
    def test_visible_turns_and_shared_history(self):
        messages = [{"role": "system", "content": "Goal"}, {"role": "user", "content": "Question"},
                    {"role": "assistant", "content": "query"}, {"role": "user", "content": "visible"}]
        def extract(name, content):
            self.assertEqual((name, content), ("fetch_s", "visible"))
            yield SimpleNamespace(doc="z", kind="fetch", text=content)
        steps = [SimpleNamespace(name="search_s"), SimpleNamespace(name="fetch_s")]
        result = visible_passages(messages, steps, extract)
        self.assertEqual(result, (Passage("z", "fetch", "visible"),))
        self.assertEqual(visible_passages(messages[:2], steps, extract), ())
        with self.assertRaises(ValueError):
            visible_passages(messages, [], extract)
        common, modes = fork(messages, "Blue")
        self.assertNotEqual(common, fork(messages, "Gold")[0])
        self.assertEqual(modes["plain"][:-1], modes["relation"][:-1])

    def test_shared_input_is_identical_and_unmodified(self):
        initial = [{"role": "system", "content": "Find a fact"},
                   {"role": "user", "content": "Who paid?"}]
        b, c = (request(initial, "South", k) for k in ("plain", "relation"))
        self.assertEqual(b[:-1], c[:-1])
        self.assertNotEqual(b[-1], c[-1])
        self.assertEqual(b[-2]["content"], "<answer>South</answer>")
        b[0]["content"] = "new"
        self.assertEqual(len(initial), 2)
        self.assertEqual(initial[0]["content"], "Find a fact")
        with self.assertRaises(ValueError):
            request(initial, "  ", "plain")

    def test_role_and_relabel(self):
        for key in ("s", "opaque", "π"):
            p = Passage(key, "snippet", TEXT)
            r = apply(example(), (p, p))
            self.assertEqual((r.answer, r.sources), ("North", (key,)))
            self.assertEqual(apply(example(), (p, Passage("x", "fetch", "None"))).answer, "North")
        for names in (("Lime", "Plum"), ("岚", "松")):
            a, b = names
            raw = example().replace("North", a).replace("South", b)
            material = [Passage("x", "fetch", TEXT.replace("North", a).replace("South", b))]
            self.assertEqual(decide("relation", b, raw, material).answer, a)

    def test_no_model_or_query_echo_and_no_title_only(self):
        for kind in ("assistant", "system", "query", "error", "title"):
            self.assertEqual(apply(example(), [Passage("x", kind, TEXT)]).answer, "South")
        self.assertEqual(apply(example(), []).answer, "South")

    def test_exact_attribution(self):
        parts = [Passage("x", "snippet", "North funded the project."),
                 Passage("y", "snippet", "South built the bridge.")]
        self.assertEqual(apply(example(), parts).reason, "invalid_citation")
        self.assertEqual(apply(example(), [*SOURCE, Passage("z", "fetch", TEXT)]).answer, "South")
        self.assertEqual(apply(example(), [Passage("s", "fetch", TEXT.lower())]).answer, "South")
        self.assertEqual(apply(example(), [Passage("s", "fetch", "True"+TEXT)]).answer, "South")
        self.assertEqual(apply(example(), [Passage("s", "fetch", TEXT.replace(" ", "\n"))]).answer, "North")
        for e in ([{"role":"bridge", "quote":TEXT}], [{"role":"support", "quote":"North"}],
                  [*PROOF, {"role":"conflict", "quote":"No such line."}]):
            self.assertEqual(apply(example(evidence=e)).answer, "South")

    def test_boundaries_and_numeric_units(self):
        for cand, text in (("Nort",TEXT), ("7","The ratio is 7.5."), ("17","Total 17,560."),
                           ("6","The result is -6."), ("12","The level is 12%."), ("7","Thing 17.")):
            raw = example(cand, evidence=[{"role":"support","quote":text}])
            self.assertEqual(apply(raw, [Passage("p","fetch",text)]).answer,"South")

    def test_uncertainty_and_missing_links(self):
        for status in ("ambiguous", "incomplete", "supported"):
            self.assertEqual(apply(example(status=status)).reason, "uncertain")
        r = apply(example("South", decision="seek", status="incomplete", missing_link="who provided funds?"))
        self.assertEqual((r.answer, r.decision), ("South", "seek"))
        for key in ("defect", "relation", "subject"):
            self.assertEqual(apply(example(**{key:""})).answer, "South")
        self.assertEqual(apply(example(missing_link="contract")).answer, "South")
        self.assertEqual(apply(example(decision="keep")).reason, "inconsistent")

    def test_scope_change_requires_support(self):
        raw = example("North", status="wrong_scope", subject="place", relation="city",
                      defect="asked for city only", evidence=[{"role":"support","quote":"City: North."}])
        self.assertEqual(decide("relation","North, Province",raw,
                                [Passage("s","fetch","City: North.")]).answer, "North")
        self.assertEqual(decide("relation","North, Province",raw,SOURCE).answer, "North, Province")

    def test_no_invalid_record_or_duplicate_key(self):
        for raw in ("", " <answer>North</answer>", example()[:-6], example(decision=[]),
                    example(conditions=1), example(evidence=[1]), example(status={}),
                    example().replace('"replace"', '"keep", "decision": "replace"'),
                    example() + "<answer>South</answer>", example() + "TODO", example(""),
                    example().replace("North", "<tool_call>North"), example(extra=5)):
            self.assertEqual(apply(raw).answer, "South")
        self.assertEqual(apply(example(),finish="length").reason,"unfinished")

    def test_same_transport_fallback_for_controls(self):
        for text in ("<answer></answer>", "<tool_call>act</tool_call><answer>Red</answer>", "error"):
            for mode in ("plain","relation"):
                r=decide(mode,"Blue",text,[])
                self.assertEqual(r.answer,"Blue")
        self.assertEqual(decide("plain","Blue","<answer>Red</answer>",[]).answer,"Red")


class SamplerTests(unittest.TestCase):
    def test_hold_and_overlap(self):
        pool = [Item("old", "first", ("a","b")), Item("dev","second",("k","j")),
                Item("hold","third",("h","i")), Item("bad","third!",("10","11")),
                Item("also_bad","other",("h","v","w","x")), Item("1","A",("a","c","d","e")),
                Item("2","B",("1","2","3")),Item("3","C",("4","5"))]
        args=({"old"},{"hold"},{"dev"})
        a, meta = choose(pool,*args,size=1)
        self.assertEqual(set(a), {"1","2","3"})
        self.assertEqual(choose(reversed(pool),*args,size=1),(a,meta))
        self.assertEqual(meta["shared_atoms"],1)
        with self.assertRaises(ValueError):
            choose(pool,*args,size=2)
        with self.assertRaises(ValueError):
            choose(pool,{"hold"},{"hold"},set(),size=1)

    def test_component_conflict_backtracking(self):
        pool = [Item("a","A",("a","b","c","d")), Item("b","B",("a","e","f","g")),
                Item("c","C",("h","i","j","d")), Item("d","D",("m","n","o")),
                Item("e","E",("p","q","r")),Item("f","F",("s","t")),Item("g","G",("u","v"))]
        selected, meta = choose(pool,set(),set(),set(),size=2)
        self.assertEqual(set(selected), set("bcdefg"))
        self.assertEqual(meta["atoms"],18)
