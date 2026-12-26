"""Offline tests. All records are synthetic and live only in a temporary directory."""
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import fetch
import prepare


class PreparationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "test.jsonl"

    def test_pinned_sources_have_unique_destinations(self):
        items = list(fetch.targets(self.root, fetch.SOURCES))
        self.assertEqual(len(items), len({p for p, _, _ in items}))
        self.assertEqual(21, len(items))
        for _, spec, route in items:
            self.assertRegex(route, r"/[0-9a-f]{40}/")
            self.assertGreater(spec["bytes"], 0)
            if "sha256" in spec:
                self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$")
            else:
                self.assertRegex(spec["git_blob"], r"^[0-9a-f]{40}$")

    @patch("fetch.subprocess.run")
    def test_no_network_on_verify_or_existing_file(self, run):
        spec = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
        item = (self.path, spec, "unused")
        with self.assertRaises(FileNotFoundError):
            fetch.retrieve(item, "", False)
        self.path.write_bytes(b"abc")
        fetch.retrieve(item, "", True)
        self.path.write_bytes(b"abd")
        with self.assertRaisesRegex(ValueError, "digest"):
            fetch.retrieve(item, "", True)
        run.assert_not_called()

    def test_population_and_stable_selection(self):
        for name, size in (("infoseek", 300), ("bcp", 830)):
            rows = [(str(i), "q" + str(i)) for i in range(size)]
            sample = prepare.choose(name, rows, prepare.PILOT[name])
            self.assertEqual(sample, prepare.choose(name, rows[::-1], len(sample)))
            self.assertEqual(len(sample), 27 if name == "infoseek" else 73)
            with self.assertRaises(ValueError):
                prepare.choose(name, rows + rows[:1], 1)

    def test_query_round_trip(self):
        rows = [("1", 'a\t"b"\nc'), ("2", "题目")]
        stream = io.StringIO(prepare.tsv(rows).decode())
        self.assertEqual(rows, [tuple(r) for r in csv.reader(stream, delimiter="\t")])

    def test_identical_selection_only(self):
        prepare.save(self.path, b"first")
        prepare.save(self.path, b"first")
        with self.assertRaises(ValueError):
            prepare.save(self.path, b"second")
        self.assertEqual(self.path.read_bytes(), b"first")

    def test_original_text_and_mapping(self):
        docs = [("00", " text\n"), ("x", "原文\t")]
        labels = {"evidence": {("1", "00")}, "golds": {("2", "x")}}
        receipt = prepare.convert(docs, self.path, 2, labels=labels)
        self.assertEqual(receipt["sha256"], prepare.digest(self.path))
        self.assertEqual(receipt["checked_pairs"], {"evidence": 1, "golds": 1})
        records = [json.loads(line) for line in self.path.read_bytes().splitlines()]
        self.assertEqual(records, [{"docid": k, "text": t} for k, t in docs])
        with self.assertRaisesRegex(ValueError, "exists"):
            prepare.convert(docs, self.path, 2)

    def test_reject_incomplete_or_ambiguous_corpora(self):
        for docs, options in (
            ([(0, "a")], {}),
            ([(0, "a"), (2, "b")], {"consecutive": True}),
            ([(0, "a"), ("0", "b")], {}),
            ([(0, "a"), (1, " ")], {}),
            ([(0, "a"), (1, "b")], {"labels": {"golds": {("q", "9")}}}),
        ):
            with self.subTest(docs=docs), self.assertRaises(ValueError):
                prepare.convert(docs, self.path, 2, **options)
            self.assertFalse(self.path.exists())

    def test_wiki_schema_and_reuse(self):
        source = self.root / "wiki.jsonl"
        source.write_text('{"id":0,"contents":"a"}\n{"id":1,"contents":"b"}\n', encoding="utf-8")
        with patch.object(prepare, "WIKI_ROWS", 2), patch.object(prepare, "checked", return_value=[source]):
            receipt = prepare.prepare_corpus(self.root, "wiki")
            self.assertEqual(receipt, prepare.prepare_corpus(self.root, "wiki"))
            path = self.root / "ready" / "data" / "corpus.jsonl"
            path.write_bytes(path.read_bytes().replace(b'"a"', b'"z"'))
            with self.assertRaisesRegex(ValueError, "stale"):
                prepare.prepare_corpus(self.root, "wiki")


if __name__ == "__main__":
    unittest.main()
