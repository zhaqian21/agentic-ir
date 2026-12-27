"""Run with the pinned upstream imports. No index, model or network required."""
from types import SimpleNamespace
import unittest

from agent_search.retrievers.lucene.adapters import LuceneBqlAdapter
from agent_search.retrievers.lucene.engine import LuceneStructuredEngine

from .check_adapter import fixture
from .lucene import scores_only
from .sieve import episode
from agent_search.agent.policies import AgentPolicy


class ScoresOnlyChecks(unittest.TestCase):
    def setup_tool(self):
        _, _, box = fixture()
        source = LuceneStructuredEngine(index_path="unused")
        # Supply already-open synthetic handles. No JVM or searcher is started.
        source._searcher_indri = source._searcher_bql = object()
        self.original = LuceneBqlAdapter(source)
        box["search_s"].engine = {"bql": self.original}
        return box

    def test_skip_unused_details_on_local_copy_only(self):
        box = self.setup_tool()
        calls = []
        hits = [SimpleNamespace(doc=n, score=s) for n, s in [(5, 3.5), (2, 2.0)]]
        stored = SimpleNamespace(document=lambda i: {"id": f"d{i}"})
        fake = SimpleNamespace(
            search=lambda q, k: SimpleNamespace(scoreDocs=hits[:k]), storedFields=lambda: stored,
            explain=lambda q, i: calls.append(i) or SimpleNamespace(toString=lambda: "title: sample"))
        with scores_only(box) as stats:
            copy = box["search_s"].ex._engine
            real = self.original._engine
            self.assertIsNot(copy, real)
            self.assertIs(copy._searcher_bql, real._searcher_bql)
            fast = copy._run(fake, "q", 2)
            self.assertEqual(calls, [])
            normal = real._run(fake, "q", 2)
            self.assertEqual([(h.doc_id, h.score) for h in normal.hits],
                             [(h.doc_id, h.score) for h in fast.hits])
            self.assertEqual(calls, [5, 2])
            self.assertEqual(stats.skipped, 2)
        self.assertIs(box["search_s"].ex, self.original)

    def test_nested_context_restore(self):
        box = self.setup_tool()
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with scores_only(box), episode(AgentPolicy(None, "x"), box):
                raise RuntimeError("cancel")
        self.assertIs(box["search_s"].ex, self.original)

    def test_wrong_engine_is_rejected(self):
        _, _, box = fixture()
        with self.assertRaises(ValueError):
            with scores_only(box):
                self.fail("Do not disable explanations on unsupported adapters")


if __name__ == "__main__":
    unittest.main()
