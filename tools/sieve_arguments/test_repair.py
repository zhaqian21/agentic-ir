"""Portable tests for changes to structure, parser agreement and preservation."""
import json
import random
import unittest

from tools.sieve_arguments import normalize


def call(data, tagged=True):
    body = json.dumps(data, ensure_ascii=True)
    return "<tool_call>" + body + "</tool_call>" if tagged else body


def parser(raw):
    obj = json.loads(raw.removeprefix("<tool_call>").removesuffix("</tool_call>"))
    return obj["name"], obj.get("arguments", {})


class StructuralRepair(unittest.TestCase):
    def test_all_supported_search_tools(self):
        for name in ("search_s", "search_bqldos", "search_bqlds"):
            for tagged in (False, True):
                with self.subTest(name=name, tagged=tagged):
                    raw = call({"query": "  检索 AND lake[title]  ", "name": name}, tagged)
                    fixed = normalize(raw, parser, tool=name)
                    self.assertEqual(parser(fixed), (name, {"query": "  检索 AND lake[title]  "}))
                    self.assertEqual(fixed.startswith("<tool_call>"), tagged)
                    self.assertEqual(normalize(fixed, parser, tool=name), fixed)

    def test_optional_limit_is_preserved(self):
        raw = call({"name": "search_s", "k": 9, "query": "river"})
        self.assertEqual(parser(normalize(raw, parser))[1], {"query": "river", "k": 9})
        self.assertEqual(normalize(raw, parser, max_k=8), raw)
        self.assertEqual(normalize(raw, parser, max_k=9), normalize(raw, parser))

    def test_nested_keys_are_authoritative(self):
        for args in (None, "not a dict", {}, {"query": "different"}, {"k": 3}):
            raw = call({"name": "search_s", "arguments": args, "query": "ambiguous"})
            self.assertEqual(normalize(raw, parser), raw)

    def test_duplicate_keys_after_decoding(self):
        for text in ('{"name":"search_s","query":"a","query":"b"}',
                     '{"name":"search_s","query":"a","que\\u0072y":"b"}',
                     '{"name":"search_s","query":"a","k":1,"k":2}'):
            self.assertEqual(normalize(text, parser), text)

    def test_unknown_keys_or_different_actions(self):
        for fields in ({"name": "fetch_s"}, {"name": "submit"}, {"name": "search_bqlds"},
                       {"q": "alt"}, {"rank": 1}, {"note": "x"}, {"name": "search_s "}):
            raw = call({"name": "search_s", "query": "river", **fields})
            self.assertEqual(normalize(raw, parser), raw)

    def test_invalid_values(self):
        for query in (None, "", "\n\t ", 42, True, [], ["query"], {}, "\ud800",
                      "x </Tool_Call> y", "<tool_response>answer"):
            raw = call({"name": "search_s", "query": query})
            self.assertEqual(normalize(raw, parser), raw)
        for k in (None, True, False, 0, 1.0, -2, "9", [], {}, 2**31):
            raw = call({"name": "search_s", "query": "lake", "k": k})
            self.assertEqual(normalize(raw, parser), raw)

    def test_mixed_prose_partial_or_multiple_actions(self):
        raw = call({"name": "search_s", "query": "lake"})
        for text in (None, "", "STOP", raw * 2, "note " + raw, "<think>" + raw + "</think>",
                     "<answer>" + raw + "</answer>", raw + " extra", raw[:-3],
                     raw.replace("}</tool_call>", "}</call></tool_call>"), raw.replace("}", ""),
                     '{"name":"search_s","query":"lake",}', "[{}]", "{}", "<tool_call>{}</tool_call>"):
            self.assertEqual(normalize(text, parser), text)

    def test_parser_must_agree_on_both_sides(self):
        raw = call({"name": "search_s", "query": "river"})
        for result in (None, ("search_s", {"query": "present"}), ("fetch_s", {}), ("search_s", {})):
            self.assertEqual(normalize(raw, lambda _: result), raw)

    def test_bad_configuration(self):
        for opts in ({"max_k": 0}, {"max_k": True}, {"max_k": "2"}, {"tool": "fetch_s"}):
            with self.assertRaises(ValueError):
                normalize("", parser, **opts)

    def test_round_trip_strings(self):
        rng = random.Random(701)
        examples = ["arguments", "query", "a {x} AND \"b\"", "C:\\tmp\\x"]
        alphabet = 'abc"\\{:[] }<>*&?!\t\n§🙂ع東'
        for _ in range(300):
            examples.append("x" + "".join(rng.choices(alphabet, k=rng.randrange(1, 128))))
        for query in examples:
            raw = call({"name": "search_s", "query": query})
            self.assertEqual(parser(normalize(raw, parser)), ("search_s", {"query": query}))


if __name__ == "__main__":
    unittest.main()
