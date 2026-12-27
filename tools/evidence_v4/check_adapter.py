"""Pinned SIEVE loop integration tests, using synthetic document units and a scripted model."""
from types import SimpleNamespace
import unittest

from agent_search.agent.loop import Task, run_episode
from agent_search.agent.policies import AgentPolicy
from agent_search.corpus.units import CodeUnit
from agent_search.retrievers.lucene.adapters import LuceneBqlAdapter
from agent_search.strategies.sieve import sieve_bm25
from agent_search.tools.base import EpisodeState

from tools.evidence_v3.sieve import tool
from .sieve import episode


class Index:
    def __init__(self):
        self.calls = []

    def search_bql_expr(self, expr, k):
        text = expr.text
        self.calls.append(text)
        hits = [SimpleNamespace(doc_id=text, score=1.)] if text in ("water", "stone") else []
        return SimpleNamespace(error=None, hits=hits)

    def count_bql_expr(self, expr):
        return int(expr.text in ("water", "stone"))

    def rank_by_terms(self, expr, k):
        return SimpleNamespace(error=None, hits=[])


def fixture():
    units = []
    for doc in ("water", "stone"):
        body = f"{doc} belongs to a valley " * 32
        units.append(CodeUnit(doc, doc, doc, 1, 1, body, title=doc, body=body,
                              sections=(("History", body),)))
    adapter = LuceneBqlAdapter(Index())
    box = sieve_bm25.toolbox(EpisodeState(question="water"), units,
                              {u.doc_id: u for u in units}, {"bql": adapter})
    return units, adapter, box


class AdapterChecks(unittest.TestCase):
    def test_all_variants_in_real_loop(self):
        traces = {}
        for mode in ("v3", "cache", "compact", "full"):
            with self.subTest(mode=mode):
                units, adapter, box = fixture()
                prompts = []
                script = iter([tool("search_s", {"query": q}) for q in ("water", "stone", "water")]
                              + [tool("fetch_s", {"rank": 1, "section": "History"}),
                                 "<answer>valley</answer>"])

                def generate(messages, **_):
                    prompts.append(messages)
                    return next(script)

                base = AgentPolicy(generate, "search {{step_budget}} times")
                prior = box["search_s"].engine
                events = []
                with episode(base, box, variant=mode, max_steps=10, record=events.append) as run:
                    def on_step(step):
                        step.hit_ids = list(box.last_hits) if step.name == "search_s" else []

                    traj = run_episode(run.policy, Task("q", "water"), box, units,
                                       max_steps=10, domain="general", on_step=on_step)
                    if run.ranking:
                        self.assertEqual(run.ranking.stats()["exact_hits"], 1)
                self.assertEqual(base.calls, 5)
                self.assertEqual(traj.final_answer, "valley")
                self.assertEqual(box.surfaced, ["water", "stone"])
                self.assertEqual(box.last_hits, ["water"])
                self.assertIn("water §History", traj.steps[3].observation)
                self.assertEqual(box["search_s"].ex, adapter)
                self.assertIs(box["search_s"].engine, prior)
                self.assertNotIn("build_messages", vars(base))
                self.assertEqual(len(adapter._engine.calls), 2 if mode in ("cache", "full") else 3)
                self.assertIn("matched:", traj.steps[2].observation)
                self.assertEqual("same card" in prompts[3][-1]["content"], mode in ("compact", "full"))
                self.assertEqual(prompts[3], prompts[4][:len(prompts[3])])
                traces[mode] = ([(s.name, s.args, s.observation) for s in traj.steps], events, prompts)
        for mode in ("cache", "compact", "full"):
            self.assertEqual(traces["v3"][:2], traces[mode][:2])
        self.assertEqual(traces["cache"], traces["v3"])
        self.assertEqual(traces["compact"], traces["full"])

    def test_cached_empty_result_retains_current_ranking(self):
        _, adapter, box = fixture()
        with episode(AgentPolicy(None, "test"), box) as run:
            for doc in ("water", "stone"):
                box.run("search_s", {"query": doc})
                self.assertIn("0 matches", box.run("search_s", {"query": "nothing"}))
                self.assertEqual(box.last_hits, [doc])
                self.assertIn(doc + " §History", box.run("fetch_s", {"rank": 1, "section": "History"}))
            self.assertEqual(run.ranking.stats()["soft_hits"], 1)
            self.assertEqual(adapter._engine.calls, ["water", "nothing", "stone"])

    def test_restore_on_error_and_reject_mixed_engines(self):
        _, adapter, box = fixture()
        base = AgentPolicy(None, "test")
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            with episode(base, box):
                raise RuntimeError("cancelled")
        self.assertNotIn("build_messages", vars(base))
        self.assertIs(box["search_s"].ex, adapter)
        adapter.dense = object()
        with self.assertRaises(ValueError):
            with episode(base, box):
                self.fail("Dense ranking must bypass reuse")
        with episode(base, box, variant="compact") as run:
            self.assertIsNone(run.ranking)


if __name__ == "__main__":
    unittest.main()
