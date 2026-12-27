"""The warm-up runs once on the shared reader and has its own empty episode."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from warm_eval import evaluate_primed
from audit import priming


class Agent:
    strategy = SimpleNamespace(name="sieve_bm25")
    rebuild = False

    def __init__(self):
        self.events = []
        self.search_ok = True
        self.states = []

    def index(self, units, key=None):
        self._units = units
        self.events.append("index")
        return self

    def toolbox(self, question):
        state = SimpleNamespace(last_hits=[], surfaced=[])
        self.states.append(state)

        def run(name, args):
            self.events.append((question, name, args))
            if not self.search_ok:
                return "ERROR"
            state.last_hits.extend(["a", "b"])
            state.surfaced.extend(["a", "b"])
            return "search: synthetic"

        return SimpleNamespace(state=state, run=run)


class StartupTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "priming.jsonl"
        self.agent = Agent()
        self.original = Agent.index

    def tearDown(self):
        self.assertIs(Agent.index, self.original)

    def test_isolated_search_before_question(self):
        def evaluate():
            attached = self.agent.index(range(16583), key="musique_structured")
            self.assertIs(attached, self.agent)
            self.assertTrue(self.path.is_file())
            box = attached.toolbox("first question")
            self.assertEqual(box.state.last_hits, [])
            self.assertEqual(box.state.surfaced, [])
            self.agent.events.append("first episode")

        with contextlib.redirect_stdout(io.StringIO()):
            evaluate_primed(Agent, evaluate, self.path)
        expected = ("index warmup", "search_s", {"query": "music", "k": 2})
        self.assertEqual(self.agent.events, ["index", expected, "first episode"])
        data = json.loads(self.path.read_text())
        self.assertEqual(data["n"], 2)
        self.assertNotIn("first question", self.path.read_text())
        stage = self.path.parent
        receipts = stage / "receipts.jsonl"
        receipts.write_text(json.dumps({"started": data["timestamp"] + 1}) + "\n")
        self.assertTrue(priming([stage]))
        with self.assertRaisesRegex(ValueError, "Mixed warm-up"):
            priming([stage, stage / "cold"])
        receipts.write_text(json.dumps({"started": data["timestamp"] - 1}) + "\n")
        with self.assertRaisesRegex(ValueError, "before warm-up"):
            priming([stage])

    def test_wrong_corpus_or_rebuild(self):
        for key, flag in [("other", False), ("musique_structured", True)]:
            self.agent.rebuild = flag
            with self.assertRaisesRegex(RuntimeError, "fixed MuSiQue"):
                evaluate_primed(Agent, lambda: self.agent.index(range(16583), key=key), self.path)
        self.assertEqual(self.agent.events, [])
        self.assertFalse(self.path.exists())

    def test_no_hits_or_index(self):
        self.agent.search_ok = False
        with self.assertRaisesRegex(RuntimeError, "warm-up failed"):
            evaluate_primed(
                Agent, lambda: self.agent.index(range(16583), key="musique_structured"), self.path
            )
        with self.assertRaisesRegex(RuntimeError, "did not open"):
            evaluate_primed(Agent, lambda: None, self.path)
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
