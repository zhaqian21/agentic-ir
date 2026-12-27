"""Synthetic fixtures only. No dataset answers or opaque IDs."""
import json
import unittest
from .blind import Reply
from .context import Card
from .citation import decode, has, inspect, locate


def card(text):
    return Card("a", "Station", text)


def find(body, value, quote=None):
    return locate({"value": value, "quote": quote or value, "id": 1}, [card(body)])


class Offsets(unittest.TestCase):
    def test_widen_just_one_sentence(self):
        body = "A port opened. Rowan made a lens. It was lost."
        citation, why = find(body, "Rowan")
        self.assertFalse(why)
        self.assertEqual(citation.method, "expanded")
        self.assertEqual(citation.quote, "Rowan made a lens.")
        self.assertIn(citation.quote, body)

    def test_never_stitch_sources(self):
        records = [card("One tree grew."), card("It was a birch.")]
        raw = dict(value="birch", quote="grew. It was a birch", id=1)
        self.assertIsNone(locate(raw, records)[0])
        self.assertIsNone(locate(dict(raw, id=True), records)[0])
        self.assertIsNone(locate(dict(raw, quote="Station", value="Station"), records)[0])
        self.assertIsNone(find("Rowan.", "Rowan")[0])

    def test_ambiguity_is_not_support(self):
        self.assertIsNone(find("Marin led the choir. Marin owns the shop.", "Marin")[0])
        item, _ = find("Marin led the choir. Marin owns the shop.", "Marin", "Marin owns the shop")
        self.assertEqual(item.statement, "Marin owns the shop.")

    def test_value_must_be_inside_quote(self):
        self.assertEqual(find("Iris moved from Lima to Rome.", "Lima", "to Rome")[1], "outside_quote")
        self.assertFalse(has("York", "Yorkshire"))
        self.assertFalse(has("a", "art"))

    def test_typography_preserves_source(self):
        item, _ = find("O’Dell founded the gallery.", "o'dell", "O'Dell founded")
        self.assertEqual(item.value, "O’Dell")
        self.assertEqual(item.quote, "O’Dell founded")
        self.assertEqual(item.method, "typography")

    def test_signed_numeric_quantities(self):
        for text, value in [("−30", "30"), ("-13.5", "13"), ("1,750", "750"),
                            ("3.5", "5"), ("100%", "100"), ("16 %", "16")]:
            self.assertIsNone(find("Reading: "+text+" units.", value)[0])
        self.assertEqual(find("The index fell to −30 points.", "−30")[0].value, "−30")
        self.assertTrue(has("7.5%", "up by 7.5%."))

    def test_untrusted_model_data(self):
        for bad in ['{"status":"open","status":"gap"}', "two {}\n{}", "[]", "", "null"]:
            self.assertEqual(decode(Reply(bad)), {})
        self.assertEqual(decode(Reply('{"status":"open"}', "length")), {})
        self.assertEqual(inspect("Q", (), Reply('{"status":[],"premises":[]}')).status, "invalid")

    def test_unlinked_and_circular(self):
        facts = [card("The fox ran to the river."), card("Toby built the lodge.")]
        data = dict(status="answer", subject="Toby", relation="built", answer="lodge", id=2,
                    quote="Toby built the lodge", premises=[dict(id=2, value="Toby", quote="Toby")])
        d = inspect("What did a fox see?", facts, Reply(json.dumps(data)))
        self.assertIn("disconnected", d.faults)
        self.assertIn("circular", d.faults)
        self.assertNotEqual(d.status, "answer")

    def test_bad_link_preserves_only_grounded_locations(self):
        data = dict(status="gap", anchor="iris", query="iris color", missing="color", premises=[
            dict(id=1, value="iris", quote="iris"), dict(id=1, value="ocean", quote="iris")])
        ev = inspect("What color was the flower?", [card("The flower was an iris.")],
                     Reply(json.dumps(data)))
        self.assertEqual(ev.status, "partial")
        self.assertEqual([p.value for p in ev.links], ["iris"])
        self.assertEqual(ev.citation_errors, 1)


if __name__ == "__main__":
    unittest.main()
