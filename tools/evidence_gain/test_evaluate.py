"""Cross-fitting, table integrity and historical outcome selection."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.evidence_gain.evaluate import (
    HERE, actions, endpoints, leave_one_out, load_inputs, parse, predict,
    prediction_error, QUERY, RULES, split, table,
)
from tools.evidence_gain.model import _weights, fit, Model
from tools.evidence_gain.search import SEARCH_FEATURES


class DevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.queries = load_inputs()
        cls.models, cls.results = leave_one_out(cls.pairs, cls.queries)
        cls.paths = table(HERE / "paths.csv")

    def test_every_query_from_same_question_is_excluded(self):
        self.assertEqual(len(self.pairs), 973)
        self.assertEqual(len(self.queries), 2907)
        self.assertEqual(len(self.models), 68)
        self.assertEqual(len(self.results), 143)
        for q in self.models:
            a, b = split(self.pairs, self.queries, q)
            self.assertFalse(any(t["num"] == q for t in a + b))
        for rows in (self.pairs, self.queries):
            weight = Counter()
            for r, w in zip(rows, _weights(rows), strict=True):
                weight[r["num"]] += w
            for total in weight.values():
                self.assertAlmostEqual(total, 1)

    def test_labels_and_identifiers_are_not_prediction_inputs(self):
        for item, expected in self.results:
            model = self.models[item["num"]]
            x = {k: item[k] for k in ("protect", "features", "search_features")}
            self.assertEqual(expected, predict(model, x))

    def test_released_fit(self):
        trained = fit(self.pairs, self.queries)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.json"
            path.write_text(json.dumps(trained.export()), encoding="utf-8")
            frozen = Model.load(path)
            data = trained.export()
            data["features"] = data["features"][::-1]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                Model.load(path)
        self.assertEqual(frozen, Model.load())
        for name in ("read", "search", "empty"):
            for left, right in zip(getattr(trained, name), getattr(frozen, name), strict=True):
                self.assertAlmostEqual(left, right, places=8)
        for item, held in self.results:
            self.assertEqual(held.change, predict(frozen, item).change)

    def test_diagnostic_outcomes(self):
        for name, scores in prediction_error(self.results).items():
            with self.subTest(name=name):
                self.assertEqual(scores["n"], 143)
                self.assertLess(scores["model_mse"], scores["constant_mse"])
        all_actions = actions(self.results, RULES["v2"])
        self.assertEqual(all_actions["reads"], 13)
        self.assertEqual(all_actions["new_support_searches_kept"], 18)
        self.assertEqual(all_actions["empty"], 0)
        self.assertEqual(all_actions["read_clues"], 0)
        subset = [(r, d) for r, d in self.results if r["arm"] == "bm25"]
        self.assertEqual(actions(subset, RULES["v1"])["empty"], 6)
        self.assertEqual(actions(subset, RULES["guard_only"])["empty"], 1)
        self.assertEqual(actions(subset, RULES["score_only"])["new_support_searches_kept"], 6)
        self.assertEqual(actions(subset, RULES["v2"])["new_support_searches_kept"], 8)

    def test_endpoint_accounting(self):
        paths = endpoints(self.paths[::-1], self.results)
        self.assertEqual(paths["reference"]["em"], 21)
        self.assertEqual(paths["v1"]["grounded_em"], 15)
        self.assertEqual(paths["v2"]["selected"], [27, 45, 63, 64, 74])
        self.assertEqual(paths["v2"]["em"], 22)
        self.assertEqual(paths["v2"]["grounded_em"], 20)
        self.assertEqual(paths["v2"]["net"], 1171823)
        self.assertEqual(paths["v2"]["recall10"], paths["reference"]["recall10"])

    def test_invalid_pair_or_prediction_rejected(self):
        for bad in (self.paths[1:], self.paths + self.paths[:1],
                    [{**self.paths[0], "call": "0"}, *self.paths[1:]],
                    [{**self.paths[0], "grounded_em": "1"}, *self.paths[1:]]):
            with self.assertRaises(ValueError):
                endpoints(bad, self.results)
        row = table(HERE / "queries.csv")[0]
        for field, value in (("call", "1"), ("depth", "nan"), ("search_clue", "2")):
            with self.assertRaises(ValueError):
                parse({**row, field: value}, SEARCH_FEATURES, QUERY)


if __name__ == "__main__":
    unittest.main()
