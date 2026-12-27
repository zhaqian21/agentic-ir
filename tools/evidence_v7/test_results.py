import unittest

from .results import ARMS, EXTRA, combine, exact_p, load, net, panels, validate


class ResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.primary = load()
        cls.extra = load(EXTRA, supplemental=True)
        cls.paired = combine(cls.primary, cls.extra)
        cls.study = panels()

    def test_original_outcomes_and_empty_draft(self):
        first = self.study["primary"]
        self.assertEqual(first["complete"]["n"], 29)
        self.assertEqual([first["planned"]["arms"][a]["correct"] for a in ARMS], [10, 10, 10])
        empty, = [r for r in self.primary if not r["a_ok"]]
        self.assertEqual((empty["num"], net(empty,"a")), (24, 1160))
        self.assertEqual(empty["b_calls"] + empty["c_calls"], 0)
        self.assertEqual([r for r in self.paired if r not in self.primary], self.extra)

    def test_panel_does_not_replace_an_existing_answer(self):
        with self.assertRaises(ValueError):
            combine(self.primary, [dict(self.extra[0], num=1)])
        with self.assertRaises(ValueError):
            combine(self.primary, self.extra*2)
        with self.assertRaises(ValueError):
            combine(self.primary, [dict(self.extra[0], hop=2)])
        self.assertEqual(self.study["paired"]["planned"]["n"],30)
        self.assertEqual([r["num"] for r in self.primary], [r["num"] for r in self.paired])

    def test_matched_endpoints(self):
        s = self.study["paired"]["planned"]
        self.assertEqual([s["arms"][a]["correct"] for a in ARMS], [10,11,10])
        self.assertEqual((s["pairs"]["b-a"]["wins"], s["pairs"]["b-a"]["losses"]), (1,0))
        self.assertEqual((s["counts"]["c_changed"], s["counts"]["c_declared"]), (0,0))
        self.assertEqual((s["counts"]["c_veto"], s["counts"]["c_mismatch"]), (1,1))
        self.assertEqual(s["pairs"]["c-a"]["tied"],30)
        self.assertEqual(s["counts"]["supported_wrong"],12)
        self.assertEqual(s["counts"]["cited_supported_wrong"],12)
        self.assertEqual(exact_p(0,0),1)
        self.assertEqual(exact_p(0,1),1)
        self.assertEqual(exact_p(0,3),0.25)

    def test_no_duplicate_billing(self):
        p = self.study["paired"]["planned"]
        self.assertEqual([p["arms"][a]["path"]["net"] for a in ARMS],[397903,671446,686922])
        self.assertEqual([p["arms"][a]["increment"]["net"] for a in ARMS],[397903,273543,289019])
        self.assertEqual(p["physical"]["net"],960465)
        physical = self.study["physical_all"]
        self.assertEqual((physical["net"],physical["calls"]), (961625,501))
        self.assertEqual(physical["input"]-physical["cached"]+physical["output"], physical["net"])
        self.assertEqual(physical["net"], p["physical"]["net"]+1160)
        self.assertEqual(physical["net"], self.study["primary"]["planned"]["physical"]["net"]+
                         self.study["supplemental"]["physical"]["net"])

    def test_retrieval_is_shared(self):
        s = self.study["paired"]
        self.assertEqual((s["planned"]["counts"]["search"],s["planned"]["counts"]["read"],
                          s["planned"]["counts"]["rank"]), (321,83,402))
        self.assertEqual(s["no_overlap"]["n"],20)
        self.assertEqual([s["no_overlap"]["arms"][a]["correct"] for a in ARMS],[8,8,8])
        self.assertEqual([s["hops"][str(h)]["n"] for h in (2,3,4)],[10]*3)
        for key in ("search","read","rank"):
            self.assertEqual(s["planned"]["counts"][key],sum(y["counts"][key] for y in s["hops"].values()))

    def test_invalid_tables(self):
        for field, v in (("b_calls",2),("a_cached",10**12),("c_f1",float("nan")),
                         ("b_changed",3),("repair",-1),("c_changed",1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(dict(self.paired[0],**{field:v}))
