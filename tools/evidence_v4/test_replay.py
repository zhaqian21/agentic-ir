import unittest

from tools.evidence_v4.compact import Turn, Window, wrap
from tools.evidence_v4.replay import audit_messages, expand
from tools.evidence_v4.test_efficiency import card, result, messages


class RecoveryChecks(unittest.TestCase):
    def test_decode_moved_rank_and_fallback(self):
        raw = result(card(flag="~"))
        moved = result(card(doc="other"), card(2, flag="~"))
        packed = Window(len).render([raw, moved])[-1]
        self.assertEqual(expand(packed.text, [raw.text]), moved.text)
        with self.assertRaises(ValueError):
            expand(packed.text, [result(card()).text])

    def test_no_external_pointer(self):
        src = result(card())
        short = Window(len).render([src, src])[-1]
        with self.assertRaises(ValueError):
            expand(short.text, [])
        with self.assertRaises(ValueError):
            expand(short.text, [short.text])

    def test_decode_fetch(self):
        fetch = Turn("fetch_s", "fetch:\n  [alpha §Lead]  " + "Content " * 20)
        text = Window(len).render([fetch, fetch])[-1].text
        self.assertEqual(expand(text, [fetch.text]), fetch.text)
        with self.assertRaises(ValueError):
            expand(text, [fetch.text.replace("Lead", "Body")])

    def test_audit_rejects_lost_evidence(self):
        source = result(card())
        before, history = messages(source, source)
        after = Window(len).messages(before, history)
        self.assertEqual(audit_messages(before, after, len)["checked"], 1)
        after[-1] = dict(role="user", content=wrap("removed"))
        with self.assertRaises(ValueError):
            audit_messages(before, after, len)

    def test_many_rank_permutations(self):
        rows = [result(*[card(j + 1, doc=str((j + r) % 12)) for j in range(12)])
                for r in range(18)]
        output = Window(len).render(rows)
        for i in range(1, len(rows)):
            self.assertEqual(output[i].cards, 12)
            self.assertEqual(expand(output[i].text, [x.text for x in output[:i]]), rows[i].text)
