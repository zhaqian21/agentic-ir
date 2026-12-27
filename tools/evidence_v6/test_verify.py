"""Independent controls for answer checks and the actual prompt boundary."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

from tools.evidence_v4.compact import wrap
from tools.evidence_v5.test_v5 import listing
from .verify import Evidence, check, evidence


def judge(q, a, text):
    return check(q, a, [Evidence(1, "a", "fetch", text)])


class Checks(unittest.TestCase):
    def test_subject_role(self):
        q = "Who defeated Ava Green?"
        for text in ("Bea defeated Ava Green.", "Ava Green was defeated by Bea."):
            self.assertEqual(judge(q, "Bea", text).state, "linked")
        self.assertEqual(judge(q, "Bea", "Ava Green defeated Bea.").reason, "direction")
        self.assertEqual(judge("Who was defeated by Ava Green?", "Bea",
                               "Ava Green defeated Bea.").state, "linked")

    def test_negative_and_distractor(self):
        q = "Where was Dana Pole born?"
        self.assertEqual(judge(q, "Cork", "Dana Pole was not born in Cork.").reason, "polarity")
        self.assertEqual(judge(q, "Cork", "Dana Pole was born in Bath and died in Cork.").reason,
                         "scope")
        self.assertEqual(judge(q, "Cork", "Cork has a large port.").state, "mention")
        self.assertEqual(judge(q, "Cork", "Dana Pole was born in Cork.").state, "linked")
        mixed = "Dana Pole was born in Cork. Dana Pole was not born in Cork."
        self.assertEqual(judge(q, "Cork", mixed).reason, "mixed")

    def test_magnitude_and_unit(self):
        q = "What was Cedar Mill's annual output?"
        self.assertEqual(judge(q, "1200", "Cedar Mill had an annual output of 1,200.").state,
                         "linked")
        self.assertEqual(judge(q, "1200", "Cedar Mill had a monthly output of 1,200.").state,
                         "conflict")
        self.assertEqual(judge(q, "1200", "Cedar Mill had an output of 1200.").state, "mention")
        self.assertEqual(judge("How many miles did River Bus travel?", "4",
                               "River Bus traveled 4 km.").state, "conflict")
        for wrong in ["1.2", "-12", "120", "12th"]:
            self.assertEqual(judge(q, "12", "Cedar Mill's annual output was " + wrong).state,
                             "missing")

    def test_title_bridge_and_witness(self):
        q = "When was the author of Green Branch born?"
        facts = [Evidence(1, "a", "title", "Green Branch"),
                 Evidence(2, "a", "snippet", "Green Branch was written by Dana Pole."),
                 Evidence(2, "b", "title", "Dana Pole"),
                 Evidence(4, "b", "fetch", "She was born in 1925.")]
        v = check(q, "1925", facts)
        self.assertEqual((v.state, v.reason, v.witness.step), ("linked", "bridge", 4))
        self.assertFalse(v.review)
        self.assertEqual(check(q, "1925", facts[2:]).state, "mention")
        self.assertEqual(check(q, "Dana Pole", [facts[2]]).state, "mention")

    def test_echo_id_and_omitted_material(self):
        p = [dict(role="system", content="secret"), dict(role="user", content="secret")]
        for text in (listing(q="secret", doc="secret"),
                     "fetch:\n  [a §secret]  Star\n[…]\nGate\n  [b §body]  Hill"):
            p += [dict(role="assistant", content="secret"), dict(role="user", content=wrap(text))]
        history = [SimpleNamespace(name=n) for n in ("search_s", "fetch_s")]
        ev = list(evidence(history, p))
        for phrase in ("secret", "Star Gate", "Gate Hill", "York", ""):
            self.assertTrue(check("Where?", phrase, ev).review)
        shifted = list(evidence(history, p[:2] + p[4:]))
        self.assertEqual(check("Where?", "Copper Harbor", shifted).state, "missing")
        self.assertEqual(shifted[0].step, 2)


if __name__ == "__main__":
    unittest.main()
